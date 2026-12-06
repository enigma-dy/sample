"""
xGaura Calibrated Poisson Multi-Market Model (V3)
================================================
Uses pre-match expected goals (h_xg, a_xg) from xGaura, applies V3 empirical
Bayesian calibration (Home x0.949, Away x0.963 pooled across 744 matches),
computes exact Poisson scoreline probabilities, and filters high-confidence
spots across:
  - Over 1.5 Goals & Over 2.5 Goals (Tot > 3.65)
  - Under 3.5 Goals, Under 2.5 Goals, Under 2.5 + BTTS No
  - BTTS - No (NG)
  - Home Straight Win (non-cup/intl)
  - Individual Team Under 0.5 & Away Team Under 1.5 (<= 0.78, no Women/Friendlies)

Usage:
  python xg_model.py --today
  python xg_model.py --tomorrow
  python xg_model.py --date 2026-11-28
  python xg_model.py --backtest
"""

import argparse
import datetime
import html as html_lib
import math
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# V3 empirical calibration ratios (pooled across 744 settled xGaura matches)
HOME_XG_SCALE = 0.949
AWAY_XG_SCALE = 0.963

HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}


def _is_friendly_or_women(league: str) -> bool:
    lg = (league or "").lower()
    return any(k in lg for k in ("friendl", "women", "fem", "u19", "u20", "u21"))


def _is_cup_or_intl(league: str) -> bool:
    lg = (league or "").lower()
    return any(k in lg for k in ("cup", "copa", "coupe", "pokal", "coppa", "trophy", "shield",
                                  "champions", "europa", "conference", "nations", "world", "euro",
                                  "qualif", "friendl", "women", "olymp"))


def pois(k: int, lam: float) -> float:
    return (lam ** k) * math.exp(-lam) / math.factorial(k)


def calibrated_probs(h_xg: float, a_xg: float, max_g: int = 10) -> dict:
    lh = max(0.05, h_xg * HOME_XG_SCALE)
    la = max(0.05, a_xg * AWAY_XG_SCALE)
    grid = [[pois(i, lh) * pois(j, la) for j in range(max_g + 1)] for i in range(max_g + 1)]

    p_o15 = sum(grid[i][j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j >= 2)
    p_o25 = sum(grid[i][j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j >= 3)
    p_u35 = sum(grid[i][j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j <= 3)
    p_u25 = sum(grid[i][j] for i in range(max_g + 1) for j in range(max_g + 1) if i + j <= 2)
    p_home = sum(grid[i][j] for i in range(max_g + 1) for j in range(max_g + 1) if i > j)
    p_btts_no = sum(grid[i][j] for i in range(max_g + 1) for j in range(max_g + 1) if i == 0 or j == 0)
    p_u25_ng = sum(
        grid[i][j]
        for i in range(max_g + 1)
        for j in range(max_g + 1)
        if (i + j <= 2) and (i == 0 or j == 0)
    )

    weak_lam = min(lh, la)
    p_weak_u05 = math.exp(-weak_lam)
    p_weak_u15 = (1.0 + weak_lam) * math.exp(-weak_lam)

    return {
        "lh_cal": round(lh, 2),
        "la_cal": round(la, 2),
        "p_o15": p_o15,
        "p_o25": p_o25,
        "p_u35": p_u35,
        "p_u25": p_u25,
        "p_home": p_home,
        "p_btts_no": p_btts_no,
        "p_u25_ng": p_u25_ng,
        "p_weak_u05": p_weak_u05,
        "p_weak_u15": p_weak_u15,
    }


def fetch_url(url: str) -> str:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=15) as r:
        return r.read().decode("utf-8", errors="replace")


def parse_xgaura_html(raw: str, date_label: str) -> list:
    fixtures = []
    for sec in raw.split('<section class="fm-lgp">')[1:]:
        h3_m = re.search(r'<h3 class="fm-lgh">(.*?)</h3>', sec, re.S)
        league = "Unknown"
        if h3_m:
            a_m = re.search(r'<a[^>]*>(.*?)</a>', h3_m.group(1), re.S)
            if a_m:
                league = html_lib.unescape(re.sub(r'<[^>]+>', '', a_m.group(1)).strip())
            else:
                sp_m = re.search(r'<span>(.*?)</span>', h3_m.group(1), re.S)
                if sp_m:
                    txt = re.sub(r'<small>.*?</small>', '', sp_m.group(1), flags=re.S)
                    league = html_lib.unescape(re.sub(r'<[^>]+>', '', txt).strip())

        for p in sec.split('<div class="fm-fxw">')[1:]:
            a_m = re.search(r'<a\s+class="([^"]*)"([^>]*)>(.*?)</a>', p, re.S)
            if not a_m:
                continue
            body = a_m.group(3)
            time_m = re.search(r'<span class="npt fm-fx-t">(.*?)</span>', body, re.S)
            kickoff = re.sub(r'<[^>]+>', '', time_m.group(1)).strip() if time_m else ""

            rows = re.findall(r'<span class="fm-fx-r">(.*?)</span>', body, re.S)
            if len(rows) < 2:
                continue

            def parse_row(r):
                nm = re.search(r'<b>(.*?)</b>', r, re.S)
                sc = re.search(r'<em class="sc">(.*?)</em>', r, re.S)
                name = html_lib.unescape(nm.group(1).strip()) if nm else ""
                sc_txt = sc.group(1).strip() if sc else ""
                return name, int(sc_txt) if sc_txt.isdigit() else None

            home, hg = parse_row(rows[0])
            away, ag = parse_row(rows[1])

            xg_m = re.search(r'<span class="xgr-xg"[^>]*><b>(.*?)</b><b>(.*?)</b></span>', body, re.S)
            if not xg_m:
                continue
            h_xg, a_xg = float(xg_m.group(1)), float(xg_m.group(2))

            fx = {
                "date": date_label,
                "kickoff": kickoff,
                "league": league,
                "home": home,
                "away": away,
                "hg": hg,
                "ag": ag,
                "tg": (hg + ag) if (hg is not None and ag is not None) else None,
                "h_xg": h_xg,
                "a_xg": a_xg,
                "xg_tot": round(h_xg + a_xg, 2),
                "xg_diff": round(abs(h_xg - a_xg), 2),
                "xg_min": round(min(h_xg, a_xg), 2),
                "xg_max": round(max(h_xg, a_xg), 2),
                "weak_team": home if h_xg <= a_xg else away,
                "strong_team": home if h_xg >= a_xg else away,
            }
            fx.update(calibrated_probs(h_xg, a_xg))
            fixtures.append(fx)
    return fixtures


# High-confidence market rules validated out-of-sample
RULES = [
    (
        "OVER 1.5 GOALS",
        "xG diff >= 1.00 & Underdog xG >= 1.00 (7d: 88.1% | OOS: 87.5%)",
        lambda f: f["xg_diff"] >= 1.00 and f["xg_min"] >= 1.00,
        lambda f: f["p_o15"],
        lambda f: f["tg"] >= 2,
    ),
    (
        "OVER 1.5 GOALS (BROADER)",
        "xG diff >= 1.00 & Underdog xG >= 0.90 (7d: 86.4% | OOS: 88.9%)",
        lambda f: f["xg_diff"] >= 1.00 and f["xg_min"] >= 0.90,
        lambda f: f["p_o15"],
        lambda f: f["tg"] >= 2,
    ),
    (
        "UNDER 3.5 GOALS",
        "Total xG <= 2.30 (7d: 85.4% | OOS: 82.4%; <=1.90 is 93.3%)",
        lambda f: f["xg_tot"] <= 2.30,
        lambda f: f["p_u35"],
        lambda f: f["tg"] <= 3,
    ),
    (
        "UNDER 2.5 GOALS",
        "Total xG <= 1.90 (7d: 80.0% | OOS: 80.0%)",
        lambda f: f["xg_tot"] <= 1.90,
        lambda f: f["p_u25"],
        lambda f: f["tg"] <= 2,
    ),
    (
        "BTTS - NO (NG)",
        "Total xG <= 1.90 OR Min team xG <= 0.70 (7d: 74-80% | OOS: 73-80%)",
        lambda f: f["xg_tot"] <= 1.90 or f["xg_min"] <= 0.70,
        lambda f: f["p_btts_no"],
        lambda f: (f["hg"] == 0 or f["ag"] == 0),
    ),
    (
        "UNDER 2.5 + BTTS NO",
        "Total xG <= 1.90 (7d: 73.3% | OOS: 80.0% vs 38.6% base)",
        lambda f: f["xg_tot"] <= 1.90,
        lambda f: f["p_u25_ng"],
        lambda f: (f["tg"] <= 2 and (f["hg"] == 0 or f["ag"] == 0)),
    ),
    (
        "INDIVIDUAL TEAM UNDER 0.5",
        "Weak team xG <= 0.70 (7d: 66.7% | OOS: 63.6% vs 35.8% base)",
        lambda f: f["xg_min"] <= 0.70,
        lambda f: f["p_weak_u05"],
        lambda f: (f["hg"] == 0 if f["h_xg"] <= f["a_xg"] else f["ag"] == 0),
    ),
    (
        "OVER 2.5 GOALS (V3)",
        "Total xG > 3.65 & (Cal P >= 66% or Tot >= 3.80)",
        lambda f: (f["p_o25"] >= 0.66 or f["xg_tot"] >= 3.80) and f["xg_tot"] > 3.65,
        lambda f: f["p_o25"],
        lambda f: f["tg"] >= 3,
    ),
    (
        "HOME STRAIGHT WIN (V3)",
        "Cal P >= 65% & non-cup/intl (check SportyBet EV <= +16%)",
        lambda f: f["p_home"] >= 0.65 and not _is_cup_or_intl(f["league"]),
        lambda f: f["p_home"],
        lambda f: f["hg"] > f["ag"],
    ),
    (
        "INDIVIDUAL TEAM UNDER 1.5 (AWAY V3)",
        "Away xG <= 0.78 & no Women/Friendlies (check EV <= +18%)",
        lambda f: f["a_xg"] <= 0.78 and not _is_friendly_or_women(f["league"]),
        lambda f: (1.0 + f["la_cal"]) * math.exp(-f["la_cal"]),
        lambda f: f["ag"] <= 1,
    ),
    (
        "INDIVIDUAL TEAM UNDER 1.5 (ANY)",
        "Weak team xG <= 0.80 (7d: 89.1% [57/64] | OOS: 88.0% [22/25])",
        lambda f: f["xg_min"] <= 0.80,
        lambda f: f["p_weak_u15"],
        lambda f: (f["hg"] <= 1 if f["h_xg"] <= f["a_xg"] else f["ag"] <= 1),
    ),
]


def run_slate(url: str, label: str):
    raw = fetch_url(url)
    fixtures = parse_xgaura_html(raw, label)
    print(f"=== xGaura Calibrated Model Picks — {label} ({len(fixtures)} fixtures scanned) ===")
    for title, desc, cond, prob_fn, _ in RULES:
        picks = sorted([f for f in fixtures if cond(f)], key=prob_fn, reverse=True)
        print(f"\n[{title}] — {desc} ({len(picks)} matches)")
        if not picks:
            print("  (No fixtures meet criteria)")
            continue
        for f in picks:
            extra = f" | Target: {f['weak_team']} U0.5/U1.5" if "INDIVIDUAL" in title else ""
            print(
                f"  {f['kickoff']:>5s} | {f['home']} vs {f['away']} [{f['league']}] "
                f"| xG {f['h_xg']:.2f}-{f['a_xg']:.2f} (tot {f['xg_tot']:.2f}, diff {f['xg_diff']:.2f}) "
                f"| Cal P={100*prob_fn(f):.1f}%{extra}"
            )


def run_backtest():
    today = datetime.date.today()
    dates = [(today - datetime.timedelta(days=i)).isoformat() for i in range(1, 8)]
    dates.reverse()

    def load_day(dt):
        try:
            raw = fetch_url(f"https://www.xgaura.com/predictions/{dt}?all=1")
            return [f for f in parse_xgaura_html(raw, dt) if f["tg"] is not None]
        except Exception:
            return []

    with ThreadPoolExecutor(max_workers=7) as ex:
        day_lists = list(ex.map(load_day, dates))
    all_fx = [f for dl in day_lists for f in dl]
    split_dt = dates[3]
    train = [f for f in all_fx if f["date"] <= split_dt]
    test = [f for f in all_fx if f["date"] > split_dt]

    print(f"=== 7-Day Backtest ({dates[0]} to {dates[-1]} | {len(all_fx)} finished fixtures) ===")
    print(f"Split: Train <= {split_dt} ({len(train)}) | Test OOS > {split_dt} ({len(test)})\n")
    for title, _, cond, prob_fn, y_fn in RULES:
        tr = [f for f in train if cond(f)]
        te = [f for f in test if cond(f)]
        al = tr + te

        def fmt(g):
            if not g:
                return "0/0 (N/A)"
            w = sum(1 for x in g if y_fn(x))
            return f"{w}/{len(g)} ({100*w/len(g):.1f}%)"

        avg_p = (100 * sum(prob_fn(x) for x in al) / len(al)) if al else 0.0
        print(f"  {title:28s} | Train: {fmt(tr):16s} | OOS: {fmt(te):16s} | All 7d: {fmt(al):16s} | Cal P={avg_p:.1f}%")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", action="store_true", help="Score today's fixtures")
    ap.add_argument("--tomorrow", action="store_true", help="Score tomorrow's fixtures")
    ap.add_argument("--date", type=str, help="Score a specific date YYYY-MM-DD")
    ap.add_argument("--backtest", action="store_true", help="Run 7-day chronological backtest")
    args = ap.parse_args()

    if args.backtest:
        run_backtest()
    elif args.tomorrow:
        run_slate("https://www.xgaura.com/tomorrow-predictions?all=1", "Tomorrow")
    elif args.date:
        run_slate(f"https://www.xgaura.com/predictions/{args.date}?all=1", args.date)
    else:
        run_slate("https://www.xgaura.com/today-predictions?all=1", "Today")
