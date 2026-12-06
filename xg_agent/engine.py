"""
Calibrated Bayesian Poisson Engine + xGaura Scraper + Live SportyBet Odds Matcher.
Zero external dependencies (Python 3 standard library only).
"""

import datetime
import html as html_lib
import json
import math
import re
import time
import unicodedata
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import db

HOME_XG_SCALE = 0.949
AWAY_XG_SCALE = 0.963
FIRST_HALF_SHARE = 0.440

XGAURA_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
}

SPORTY_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Referer": "https://www.sportybet.com/ng/",
    "Accept": "*/*",
    "clientid": "web",
    "operid": "2",
    "platform": "web",
}

FACT = [math.factorial(i) for i in range(12)]


def pois(k: int, lam: float) -> float:
    return math.exp(-lam) * (lam ** k) / FACT[k]


def fetch_text(url: str, headers: dict = None, timeout: int = 18) -> str:
    req = urllib.request.Request(url, headers=headers or XGAURA_HEADERS)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read().decode("utf-8", errors="replace")


def compute_probs(h_xg: float, a_xg: float, league_mult: float = 1.0, h_scale: float = HOME_XG_SCALE, a_scale: float = AWAY_XG_SCALE) -> dict:
    lh = max(0.05, h_xg * h_scale * league_mult)
    la = max(0.05, a_xg * a_scale * league_mult)
    ph = [pois(i, lh) for i in range(11)]
    pa = [pois(j, la) for j in range(11)]

    p_o15 = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i + j >= 2)
    p_o25 = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i + j >= 3)
    p_o35 = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i + j >= 4)
    p_u35 = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i + j <= 3)
    p_u25 = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i + j <= 2)
    p_u15 = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i + j <= 1)
    p_ng = sum(ph[i] * pa[j] for i in range(11) for j in range(11) if i == 0 or j == 0)
    p_draw = sum(ph[i] * pa[i] for i in range(11))
    p_home = sum(ph[i] * pa[j] for i in range(11) for j in range(i))
    p_away = sum(ph[i] * pa[j] for i in range(11) for j in range(i + 1, 11))
    p_gg_o25 = sum(ph[i] * pa[j] for i in range(1, 11) for j in range(1, 11) if i + j >= 3)
    p_away_u15 = pa[0] + pa[1]

    ph1 = [pois(i, lh * FIRST_HALF_SHARE) for i in range(8)]
    pa1 = [pois(j, la * FIRST_HALF_SHARE) for j in range(8)]
    p_1h_u15 = sum(ph1[i] * pa1[j] for i in range(8) for j in range(8) if i + j <= 1)
    p_1h_draw = sum(ph1[i] * pa1[i] for i in range(8))
    p_1h_u05 = ph1[0] * pa1[0]

    return {
        "lh_cal": round(lh, 2),
        "la_cal": round(la, 2),
        "p_o15": p_o15,
        "p_o25": p_o25,
        "p_o35": p_o35,
        "p_u35": p_u35,
        "p_u25": p_u25,
        "p_u15": p_u15,
        "p_ng": p_ng,
        "p_draw": p_draw,
        "p_home": p_home,
        "p_away": p_away,
        "p_gg_o25": p_gg_o25,
        "p_away_u15": p_away_u15,
        "p_1h_u15": p_1h_u15,
        "p_1h_draw": p_1h_draw,
        "p_1h_u05": p_1h_u05,
    }


def parse_xgaura_page(raw: str, match_date: str) -> list:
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
            attrs, body = a_m.group(2), a_m.group(3)
            href_m = re.search(r'href="([^"]+)"', attrs)
            match_url = ("https://www.xgaura.com" + href_m.group(1)) if href_m else ""

            time_m = re.search(r'<span class="npt fm-fx-t">(.*?)</span>', body, re.S)
            kickoff = re.sub(r'<[^>]+>', '', time_m.group(1)).strip() if time_m else ""
            # Normalize kickoff like "18:45Sat 28 Nov" -> "18:45"
            hm_m = re.match(r'^(\d{2}:\d{2})', kickoff)
            kickoff_clean = hm_m.group(1) if hm_m else kickoff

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
            fixtures.append({
                "match_date": match_date,
                "kickoff": kickoff_clean,
                "raw_status": kickoff,
                "league": league,
                "home": home,
                "away": away,
                "match_url": match_url,
                "hg": hg,
                "ag": ag,
                "tg": (hg + ag) if (hg is not None and ag is not None) else None,
                "h_xg": h_xg,
                "a_xg": a_xg,
                "xg_tot": round(h_xg + a_xg, 2),
                "xg_diff": round(abs(h_xg - a_xg), 2),
                "xg_min": round(min(h_xg, a_xg), 2),
            })
    return fixtures


# --- SportyBet Live Odds Matcher ---

def _norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii").lower()
    for drop in (" fc", " sc", " cf", " ac", " as", " rc", " us", " fsv", " vfb", " kvc", " sk", " pec", " sv"):
        s = s.replace(drop, " ")
    s = re.sub(r"[^a-z0-9 ]+", " ", s)
    return " ".join(s.split())


def _overlap(a: str, b: str) -> float:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    if na in nb or nb in na:
        return 0.9
    ta, tb = [t for t in na.split() if len(t) >= 2], set(t for t in nb.split() if len(t) >= 2)
    if not ta:
        return 0.0
    return sum(1 for t in ta if t in tb) / len(ta)


def fetch_sporty_catalog(max_pages: int = 12) -> list:
    events = []
    seen = set()
    for page in range(1, max_pages + 1):
        url = (
            f"https://www.sportybet.com/api/ng/factsCenter/pcUpcomingEvents"
            f"?sportId=sr:sport:1&marketId=18,68&pageSize=100&pageNum={page}&option=1&_t={int(time.time()*1000)}"
        )
        try:
            data = json.loads(fetch_text(url, headers=SPORTY_HEADERS, timeout=15))
        except Exception:
            break
        if data.get("bizCode") != 10000:
            break
        d = data.get("data") or {}
        for t in d.get("tournaments") or []:
            for ev in t.get("events") or []:
                eid = ev.get("eventId")
                if not eid or eid in seen or ev.get("status") != 0:
                    continue
                seen.add(eid)
                events.append({
                    "eventId": eid,
                    "home": ev.get("homeTeamName", ""),
                    "away": ev.get("awayTeamName", ""),
                    "markets": ev.get("markets") or [],
                })
        if page * 100 >= (d.get("totalNum") or 0):
            break
    return events


def match_sporty_event(home: str, away: str, catalog: list) -> dict:
    best, best_sc = None, 0.0
    for ev in catalog:
        hs = _overlap(home, ev["home"])
        as_ = _overlap(away, ev["away"])
        if hs >= 0.5 and as_ >= 0.5:
            sc = 0.5 * (hs + as_)
            if sc > best_sc:
                best_sc, best = sc, ev
    return best


def fetch_sporty_event_markets(event_id: str) -> list:
    url = f"https://www.sportybet.com/api/ng/factsCenter/event?eventId={event_id}&productId=3&_t={int(time.time()*1000)}"
    try:
        data = json.loads(fetch_text(url, headers=SPORTY_HEADERS, timeout=12))
        if data.get("bizCode") == 10000:
            return (data.get("data") or {}).get("markets") or []
    except Exception:
        pass
    return []


def extract_sporty_odds(markets: list, market_id: str, specifier: str, outcome_id: str):
    for m in markets:
        if str(m.get("id")) != str(market_id):
            continue
        spec = (m.get("specifier") or "").strip()
        if specifier and spec != specifier:
            continue
        if not specifier and spec:
            continue
        for o in m.get("outcomes") or []:
            if str(o.get("id")) == str(outcome_id) and o.get("isActive", 1) == 1:
                try:
                    val = float(o.get("odds"))
                    if val > 1.0:
                        return val
                except (TypeError, ValueError):
                    pass
    return None


def _is_cup_or_intl(league: str) -> bool:
    lg = (league or "").lower()
    return any(k in lg for k in ("cup", "copa", "uefa", "afc", "caf", "pokal", "trophy", "shield", "champions", "europa", "conference", "libertadores", "friendl"))


def _is_friendly_or_women(league: str, home: str = "", away: str = "") -> bool:
    txt = f"{league or ''} {home or ''} {away or ''}".lower()
    return any(
        k in txt
        for k in (
            "friendl", "women", "fem", "primavera", "reserve", "youth",
            "u18", "u19", "u20", "u21", "u23", " w ",
        )
    ) or (home or "").endswith(" W") or (away or "").endswith(" W")


# Focused V3.1 core markets (pruned losing BTTS-No, 1X2 Straight Wins, Away U1.5, O1.5, GG+O2.5)
MARKET_RULES = [
    {
        "market": "Under 3.5 Goals",
        "cond": lambda f: f["xg_tot"] <= 2.10,
        "prob_key": "p_u35",
        "sel_fn": lambda f: "Under 3.5 Goals",
        "sporty": ("18", "total=3.5", "13"),
        "min_ev": 0.02,
        "min_odds_floor": 1.01,
    },
    {
        "market": "1st Half Under 1.5",
        "cond": lambda f: f["xg_tot"] <= 1.90,
        "prob_key": "p_1h_u15",
        "sel_fn": lambda f: "1st Half Under 1.5",
        "sporty": ("68", "total=1.5", "13"),
        "min_ev": 0.02,
        "min_odds_floor": 1.01,
    },
    {
        "market": "Over 2.5 Goals",
        "cond": lambda f: (f["p_o25"] >= 0.66 or f["xg_tot"] >= 3.80) and f["xg_tot"] > 3.65,
        "prob_key": "p_o25",
        "sel_fn": lambda f: "Over 2.5 Goals (V3.1 Tot>3.65)",
        "sporty": ("18", "total=2.5", "12"),
        "min_ev": 0.02,
        "min_odds_floor": 1.01,
    },
    {
        "market": "Under 2.5 Goals",
        "cond": lambda f: f["xg_tot"] <= 2.15,
        "prob_key": "p_u25",
        "sel_fn": lambda f: "Under 2.5 Goals",
        "sporty": ("18", "total=2.5", "13"),
        "min_ev": 0.02,
        "min_odds_floor": 1.48,
    },
    {
        "market": "Over 3.5 Goals",
        "cond": lambda f: f["xg_tot"] >= 4.00,
        "prob_key": "p_o35",
        "sel_fn": lambda f: "Over 3.5 Goals",
        "sporty": ("18", "total=3.5", "12"),
        "min_ev": 0.02,
        "min_odds_floor": 1.01,
    },
    {
        "market": "1st Half Draw",
        "cond": lambda f: f["xg_tot"] <= 2.15,
        "prob_key": "p_1h_draw",
        "sel_fn": lambda f: "1st Half Draw (HT X)",
        "sporty": ("60", "", "2"),
        "min_ev": 0.02,
        "min_odds_floor": 1.01,
    },
    {
        "market": "1st Half Under 0.5",
        "cond": lambda f: f["xg_tot"] <= 1.90,
        "prob_key": "p_1h_u05",
        "sel_fn": lambda f: "1st Half Under 0.5 (HT 0-0)",
        "sporty": ("68", "total=0.5", "13"),
        "min_ev": 0.02,
        "min_odds_floor": 1.01,
    },
    {
        "market": "Under 1.5 Goals",
        "cond": lambda f: f["xg_tot"] <= 2.15,
        "prob_key": "p_u15",
        "sel_fn": lambda f: "Under 1.5 Goals",
        "sporty": ("18", "total=1.5", "13"),
        "min_ev": 0.02,
        "min_odds_floor": 2.50,
    },
    {
        "market": "Full Time Draw",
        "cond": lambda f: f["xg_tot"] <= 2.50 and f["xg_diff"] <= 0.20,
        "prob_key": "p_draw",
        "sel_fn": lambda f: "Full Time Draw (X)",
        "sporty": ("1", "", "2"),
        "min_ev": 0.00,
        "min_odds_floor": 3.30,
    },
]


def run_scan(days_ahead: int = 7) -> dict:
    started_at = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"
    db.init_db()
    h_scale, a_scale = db.get_global_calibration_scales()
    lg_mults = db.get_league_shrinkage_multipliers()

    today = datetime.date.today()
    targets = []
    for offset in range(max(1, days_ahead)):
        dt = today + datetime.timedelta(days=offset)
        dt_str = dt.isoformat()
        if offset == 0:
            url = "https://www.xgaura.com/today-predictions?all=1"
        elif offset == 1:
            url = "https://www.xgaura.com/tomorrow-predictions?all=1"
        else:
            url = f"https://www.xgaura.com/predictions/{dt_str}?all=1"
        targets.append((dt_str, url))

    all_upcoming = []
    for dt_str, url in targets:
        try:
            raw = fetch_text(url)
            for f in parse_xgaura_page(raw, dt_str):
                # Only pre-match fixtures (no final score yet and has HH:MM kickoff), excluding youth/women/friendlies
                if f["tg"] is None and re.match(r"^\d{2}:\d{2}$", f["kickoff"]) and not _is_friendly_or_women(f["league"], f["home"], f["away"]):
                    mult = lg_mults.get(f["league"], 1.0)
                    f.update(compute_probs(f["h_xg"], f["a_xg"], mult, h_scale=h_scale, a_scale=a_scale))
                    all_upcoming.append(f)
        except Exception:
            pass

    # Fetch SportyBet catalog once for live odds enrichment (up to 2,000 events across the week)
    sporty_catalog = fetch_sporty_catalog(max_pages=20)

    # Pre-match all qualifying fixtures and fetch their full SportyBet markets concurrently
    qualified_pairs = []
    eids_to_fetch = {}
    for f in all_upcoming:
        matched_rules = [r for r in MARKET_RULES if r["cond"](f)]
        if not matched_rules:
            continue
        sp_ev = match_sporty_event(f["home"], f["away"], sporty_catalog)
        if sp_ev:
            eids_to_fetch[sp_ev["eventId"]] = sp_ev["markets"]
        qualified_pairs.append((f, matched_rules, sp_ev))

    event_market_cache = {}
    if eids_to_fetch:
        def _load_mkts(item):
            eid, fallback = item
            return eid, (fetch_sporty_event_markets(eid) or fallback)
        with ThreadPoolExecutor(max_workers=8) as ex:
            for eid, mkts in ex.map(_load_mkts, eids_to_fetch.items()):
                event_market_cache[eid] = mkts

    new_count = 0
    total_qualified = 0
    value_count = 0

    for f, matched_rules, sp_ev in qualified_pairs:
        sp_markets = event_market_cache.get(sp_ev["eventId"], []) if sp_ev else []

        for r in matched_rules:
            prob = f[r["prob_key"]]
            min_odds = max(r.get("min_odds_floor", 1.01), round(1.0 / max(0.01, prob), 2))
            mid, spec, oid = r["sporty"]
            live_odds = extract_sporty_odds(sp_markets, mid, spec, oid) if sp_markets else None
            ev = round(prob * live_odds - 1.0, 4) if live_odds else None
            max_ev = r.get("max_ev_cap", 9.9)
            if live_odds is None:
                tier = "NO_ODDS"
            elif live_odds >= r.get("min_odds_floor", 1.01) and r["min_ev"] <= ev <= max_ev:
                tier = "VALUE"
                value_count += 1
            else:
                tier = "LOW_ODDS"

            inserted = db.upsert_pick({
                "match_date": f["match_date"],
                "kickoff": f["kickoff"],
                "league": f["league"],
                "home": f["home"],
                "away": f["away"],
                "match_url": f["match_url"],
                "market": r["market"],
                "selection": r["sel_fn"](f),
                "h_xg": f["h_xg"],
                "a_xg": f["a_xg"],
                "cal_prob": round(prob, 4),
                "min_odds": min_odds,
                "live_odds": live_odds,
                "ev": ev,
                "tier": tier,
            })
            total_qualified += 1
            if inserted:
                new_count += 1

    summary = f"Scanned {len(all_upcoming)} upcoming | {total_qualified} picks ({new_count} new, {value_count} +EV) | {len(sporty_catalog)} Sporty events"
    db.log_run("scan", started_at, summary, ok=True)
    return {"scanned": len(all_upcoming), "qualified": total_qualified, "new": new_count, "value": value_count, "summary": summary}
