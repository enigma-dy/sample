"""
24/7 VPS xG Value Agent Server + Background Scheduler + Live Web Dashboard.
Zero external dependencies (Python 3 stdlib only).

Env vars:
  PORT=8080
  HOST=0.0.0.0
  SCAN_INTERVAL_MIN=60
  GRADE_INTERVAL_MIN=30
  XG_DB_PATH=./data/xg_agent.db
"""

import json
import os
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import db
import engine
import grader

HOST = os.environ.get("HOST", "0.0.0.0")
PORT = int(os.environ.get("PORT", "8080"))
SCAN_DAYS_AHEAD = int(os.environ.get("SCAN_DAYS_AHEAD", "7"))
SCAN_INTERVAL_MIN = int(os.environ.get("SCAN_INTERVAL_MIN", "60"))
GRADE_INTERVAL_MIN = int(os.environ.get("GRADE_INTERVAL_MIN", "30"))

_run_lock = threading.Lock()


def safe_scan():
    if not _run_lock.acquire(blocking=False):
        return {"busy": True, "summary": "Another job is running"}
    try:
        return engine.run_scan(days_ahead=SCAN_DAYS_AHEAD)
    except Exception as e:
        return {"error": str(e)}
    finally:
        _run_lock.release()


def safe_grade():
    if not _run_lock.acquire(blocking=False):
        return {"busy": True, "summary": "Another job is running"}
    try:
        return grader.run_grade()
    except Exception as e:
        return {"error": str(e)}
    finally:
        _run_lock.release()


def scheduler_loop():
    # Initial run on startup
    time.sleep(2)
    print("[scheduler] Running initial scan + grade...", flush=True)
    print("[scheduler] scan:", safe_scan(), flush=True)
    print("[scheduler] grade:", safe_grade(), flush=True)

    last_scan = time.time()
    last_grade = time.time()
    while True:
        time.sleep(30)
        now = time.time()
        if now - last_scan >= SCAN_INTERVAL_MIN * 60:
            print("[scheduler] Periodic scan...", flush=True)
            print("[scheduler] scan:", safe_scan(), flush=True)
            last_scan = time.time()
        if now - last_grade >= GRADE_INTERVAL_MIN * 60:
            print("[scheduler] Periodic grade...", flush=True)
            print("[scheduler] grade:", safe_grade(), flush=True)
            last_grade = time.time()


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>xG Value Agent — 24/7 Dashboard</title>
<style>
  :root{--bg:#0b0f19;--card:#131a2a;--border:#232f47;--text:#e6edf7;--muted:#8b9bb8;--green:#22c55e;--red:#ef4444;--amber:#f59e0b;--blue:#3b82f6;}
  *{box-sizing:border-box;margin:0;padding:0}
  body{background:var(--bg);color:var(--text);font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;line-height:1.45;padding:18px;max-width:1280px;margin:0 auto}
  header{display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;margin-bottom:18px;padding-bottom:14px;border-bottom:1px solid var(--border)}
  h1{font-size:1.35rem;font-weight:700}
  h1 span{color:var(--green)}
  .btns{display:flex;gap:8px;flex-wrap:wrap}
  button{background:var(--blue);color:#fff;border:none;padding:8px 14px;border-radius:8px;font-weight:600;cursor:pointer;font-size:.85rem}
  button.sec{background:#1f2a40;border:1px solid var(--border)}
  button:disabled{opacity:.5;cursor:wait}
  .kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin-bottom:20px}
  .kpi{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px}
  .kpi small{color:var(--muted);display:block;font-size:.75rem;text-transform:uppercase;letter-spacing:.05em}
  .kpi b{font-size:1.45rem;display:block;margin-top:4px}
  .pos{color:var(--green)} .neg{color:var(--red)} .warn{color:var(--amber)}
  .panel{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:16px;margin-bottom:18px;overflow-x:auto}
  .panel h2{font-size:1rem;margin-bottom:12px;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px}
  .filters{display:flex;gap:8px;flex-wrap:wrap}
  select{background:#0f1523;color:var(--text);border:1px solid var(--border);padding:6px 10px;border-radius:6px;font-size:.85rem}
  table{width:100%;border-collapse:collapse;font-size:.85rem;min-width:720px}
  th,td{padding:9px 10px;text-align:left;border-bottom:1px solid var(--border)}
  th{color:var(--muted);font-size:.75rem;text-transform:uppercase;letter-spacing:.04em}
  .badge{display:inline-block;padding:2px 8px;border-radius:99px;font-size:.72rem;font-weight:700}
  .b-val{background:rgba(34,197,94,.16);color:var(--green)}
  .b-low{background:rgba(245,158,11,.15);color:var(--amber)}
  .b-no{background:rgba(139,155,184,.15);color:var(--muted)}
  .b-won{background:var(--green);color:#052e16}
  .b-lost{background:var(--red);color:#fff}
  .b-pend{background:#1f2a40;color:#cbd5e1}
  .mgrid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:14px;margin-bottom:18px}
  .mcard{background:var(--card);border:1px solid var(--border);border-radius:10px;padding:14px}
  .mcard-hd{display:flex;justify-content:space-between;align-items:baseline;margin-bottom:8px;padding-bottom:8px;border-bottom:1px solid var(--border)}
  .mcard-hd b{font-size:.95rem}
  .mcard-hd small{color:var(--green);font-weight:700;font-size:.76rem}
  .mcard-row{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:6px 0;border-bottom:1px solid rgba(35,47,71,.5);font-size:.82rem}
  .mcard-row:last-child{border-bottom:none}
  #msg{font-size:.82rem;color:var(--muted);margin-bottom:12px}
</style>
</head>
<body>
<header>
  <div><h1><span>xG</span> Value Agent · 24/7 Live</h1><small style="color:var(--muted)">Calibrated Bayesian Poisson + SportyBet Live Odds +EV Filter</small></div>
  <div class="btns">
    <button id="btnScan" onclick="trigger('/api/scan','btnScan')">Scan Now</button>
    <button id="btnGrade" class="sec" onclick="trigger('/api/grade','btnGrade')">Grade Now</button>
    <button class="sec" onclick="refresh()">Refresh</button>
  </div>
</header>
<div id="msg"></div>
<div class="kpis" id="kpis"></div>

<div class="panel">
  <h2>High Hit-Rate Individual Markets (Upcoming Pending)
    <div class="filters">
      <select id="imTier" onchange="loadIndivMarkets()"><option value="ALL">All Pending</option><option value="VALUE">+EV Value Only</option></select>
    </div>
  </h2>
  <div class="mgrid" id="indivGrid"></div>
</div>

<div class="panel">
  <h2>Market Performance (Settled Picks)</h2>
  <table><thead><tr><th>Market</th><th>Pending</th><th>Won</th><th>Lost</th><th>Win Rate</th><th>PnL (1u)</th><th>ROI</th></tr></thead><tbody id="mktBody"></tbody></table>
</div>

<div class="panel">
  <h2>Combined Best Picks (All Markets)
    <div class="filters">
      <select id="fStatus" onchange="loadPicks()"><option value="PENDING">Pending</option><option value="ALL">All Status</option><option value="WON">Won</option><option value="LOST">Lost</option></select>
      <select id="fTier" onchange="loadPicks()"><option value="VALUE">+EV Value Only</option><option value="ALL">All Tiers</option><option value="LOW_ODDS">Low Odds</option><option value="NO_ODDS">No Odds</option></select>
      <select id="fMarket" onchange="loadPicks()"><option value="ALL">All Markets</option></select>
    </div>
  </h2>
  <table><thead><tr><th>Date / KO</th><th>Match</th><th>League</th><th>Market / Selection</th><th>xG (H–A)</th><th>Cal P</th><th>Min Odds</th><th>Sporty Odds</th><th>EV</th><th>Tier</th><th>Status / Score</th></tr></thead><tbody id="picksBody"></tbody></table>
</div>

<div class="panel">
  <h2>Recent Background Runs</h2>
  <table><thead><tr><th>Type</th><th>Finished (UTC)</th><th>Summary</th></tr></thead><tbody id="runsBody"></tbody></table>
</div>

<script>
async function trigger(ep, btnId){
  const b=document.getElementById(btnId); b.disabled=true;
  document.getElementById('msg').textContent='Running '+ep+'...';
  try{
    const r=await fetch(ep,{method:'POST'}); const j=await r.json();
    document.getElementById('msg').textContent=j.summary||j.error||JSON.stringify(j);
    await refresh();
  }finally{b.disabled=false;}
}
async function loadStats(){
  const s=await (await fetch('/api/status')).json();
  const pnlCls=s.pnl>=0?'pos':'neg';
  document.getElementById('kpis').innerHTML=`
    <div class="kpi"><small>Win Rate</small><b class="${s.win_rate>=60?'pos':''}">${s.settled?s.win_rate+'%':'—'}</b></div>
    <div class="kpi"><small>Settled (W–L)</small><b>${s.won} – ${s.lost}</b></div>
    <div class="kpi"><small>Pending (+EV)</small><b class="pos">${s.pending} (${s.value_pending} +EV)</b></div>
    <div class="kpi"><small>Net PnL / ROI</small><b class="${pnlCls}">${s.pnl>=0?'+':''}${s.pnl}u (${s.roi}%)</b></div>
    <div class="kpi"><small>Bayesian DB Matches</small><b>${s.settled_matches_db}</b></div>
  `;
  const mkSel=document.getElementById('fMarket'); const cur=mkSel.value;
  mkSel.innerHTML='<option value="ALL">All Markets</option>'+s.by_market.map(m=>`<option value="${m.market}">${m.market} (${m.total})</option>`).join('');
  mkSel.value=cur||'ALL';
  document.getElementById('mktBody').innerHTML=s.by_market.length?s.by_market.map(m=>`<tr>
    <td><b>${m.market}</b></td><td>${m.pending}</td><td>${m.won}</td><td>${m.lost}</td>
    <td>${m.win_rate!==null?m.win_rate+'%':'—'}</td>
    <td class="${m.pnl>=0?'pos':'neg'}">${m.pnl>=0?'+':''}${m.pnl}u</td>
    <td class="${(m.roi||0)>=0?'pos':'neg'}">${m.roi!==null?m.roi+'%':'—'}</td></tr>`).join(''):'<tr><td colspan="7" style="color:var(--muted)">No picks yet</td></tr>';
  document.getElementById('runsBody').innerHTML=s.recent_runs.map(r=>`<tr><td><b>${r.run_type}</b></td><td>${r.finished_at}</td><td>${r.summary}</td></tr>`).join('');
}
async function loadPicks(){
  const st=document.getElementById('fStatus').value, tr=document.getElementById('fTier').value, mk=document.getElementById('fMarket').value;
  const qs=new URLSearchParams({status:st,tier:tr,market:mk});
  const rows=await (await fetch('/api/picks?'+qs)).json();
  document.getElementById('picksBody').innerHTML=rows.length?rows.map(p=>{
    const tCls=p.tier==='VALUE'?'b-val':(p.tier==='LOW_ODDS'?'b-low':'b-no');
    const sCls=p.status==='WON'?'b-won':(p.status==='LOST'?'b-lost':'b-pend');
    const evTxt=p.ev!==null?((p.ev>=0?'+':'')+(p.ev*100).toFixed(1)+'%'):'—';
    const sc=p.ft_score?` (${p.ft_score}${p.ht_score?' / HT '+p.ht_score:''})`:'';
    return `<tr>
      <td>${p.match_date}<br><small style="color:var(--muted)">${p.kickoff}</small></td>
      <td><b>${p.home}</b> vs <b>${p.away}</b></td>
      <td><small style="color:var(--muted)">${p.league}</small></td>
      <td><b>${p.market}</b><br><small style="color:var(--muted)">${p.selection}</small></td>
      <td>${p.h_xg.toFixed(2)} – ${p.a_xg.toFixed(2)}</td>
      <td>${(p.cal_prob*100).toFixed(1)}%</td>
      <td>≥ ${p.min_odds.toFixed(2)}</td>
      <td><b>${p.live_odds?p.live_odds.toFixed(2):'—'}</b></td>
      <td class="${(p.ev||0)>0?'pos':'neg'}">${evTxt}</td>
      <td><span class="badge ${tCls}">${p.tier}</span></td>
      <td><span class="badge ${sCls}">${p.status}</span>${sc}</td>
    </tr>`;
  }).join(''):'<tr><td colspan="11" style="color:var(--muted)">No matching picks</td></tr>';
}
const MARKET_META = [
  {name:'Under 3.5 Goals', ref:'V2 · 92.7% Sharp'},
  {name:'Over 1.5 Goals', ref:'V2 · 91.1% Sharp'},
  {name:'Away Straight Win', ref:'V2 · 87.6% (+7.8% ROI)'},
  {name:'Away Team Under 1.5', ref:'V2 · 85.9%–89.1% Sharp'},
  {name:'Home Straight Win', ref:'V2 · 82.7% (+4.6% ROI)'},
  {name:'1st Half Under 1.5', ref:'V2 · 92.6% OOS'},
  {name:'Over 2.5 Goals', ref:'V2 · 82.6% OOS'},
  {name:'Under 2.5 Goals', ref:'V2 · 77.8% OOS (@>=1.48)'},
  {name:'BTTS - No (NG)', ref:'V2 · 62.8%–81.2%'},
  {name:'Over 3.5 Goals', ref:'V1 · 63.2% OOS'},
  {name:'GG + Over 2.5', ref:'V1 · 63.0% OOS'},
  {name:'1st Half Draw', ref:'V1 · 53%–85%'},
  {name:'1st Half Under 0.5', ref:'V1 · 43.6%–85.7%'},
  {name:'Under 1.5 Goals', ref:'V2 · 45.7% (@>=2.50)'},
  {name:'Full Time Draw', ref:'V1 · 37.4% (@>=3.30)'},
];
async function loadIndivMarkets(){
  const tier=document.getElementById('imTier').value;
  const rows=await (await fetch('/api/picks?status=PENDING&tier='+encodeURIComponent(tier)+'&limit=400')).json();
  const byM={};
  for(const r of rows){ (byM[r.market]=byM[r.market]||[]).push(r); }
  document.getElementById('indivGrid').innerHTML=MARKET_META.map(m=>{
    const list=(byM[m.name]||[]).sort((a,b)=>(b.ev??-9)-(a.ev??-9)||b.cal_prob-a.cal_prob);
    const body=list.length?list.slice(0,12).map(p=>{
      const tCls=p.tier==='VALUE'?'b-val':(p.tier==='LOW_ODDS'?'b-low':'b-no');
      const odds=p.live_odds?`@${p.live_odds.toFixed(2)}`:`min ${p.min_odds.toFixed(2)}`;
      const ev=p.ev!==null?` (${p.ev>=0?'+':''}${(p.ev*100).toFixed(1)}%)`:'';
      return `<div class="mcard-row">
        <div><b>${p.home} vs ${p.away}</b><br><small style="color:var(--muted)">${p.match_date} ${p.kickoff} · ${p.league} · xG ${p.h_xg.toFixed(2)}-${p.a_xg.toFixed(2)}</small></div>
        <div style="text-align:right;white-space:nowrap"><span class="badge ${tCls}">${odds}${ev}</span><br><small style="color:var(--muted)">Cal ${(p.cal_prob*100).toFixed(0)}%</small></div>
      </div>`;
    }).join(''):'<div style="color:var(--muted);font-size:.8rem;padding:6px 0">No matching fixtures</div>';
    return `<div class="mcard"><div class="mcard-hd"><b>${m.name} (${list.length})</b><small>${m.ref}</small></div>${body}</div>`;
  }).join('');
}
async function refresh(){ await loadStats(); await loadIndivMarkets(); await loadPicks(); }
refresh();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def _send_json(self, obj, code=200):
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _send_html(self, html_str, code=200):
        body = html_str.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            return self._send_html(DASHBOARD_HTML)
        if parsed.path == "/api/status":
            return self._send_json(db.get_stats())
        if parsed.path == "/api/picks":
            qs = urllib.parse.parse_qs(parsed.query)
            status = (qs.get("status") or ["ALL"])[0]
            tier = (qs.get("tier") or ["ALL"])[0]
            market = (qs.get("market") or ["ALL"])[0]
            limit = int((qs.get("limit") or ["200"])[0])
            return self._send_json(db.list_picks(status=status, tier=tier, market=market, limit=limit))
        if parsed.path == "/health":
            return self._send_json({"ok": True})
        self._send_json({"error": "not found"}, code=404)

    def do_POST(self):
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/api/scan":
            return self._send_json(safe_scan())
        if parsed.path == "/api/grade":
            return self._send_json(safe_grade())
        self._send_json({"error": "not found"}, code=404)

    def log_message(self, fmt, *args):
        print(f"[http] {self.address_string()} - {fmt % args}", flush=True)


def main():
    db.init_db()
    t = threading.Thread(target=scheduler_loop, daemon=True)
    t.start()
    srv = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"[server] xG Value Agent listening on http://{HOST}:{PORT} (scan every {SCAN_INTERVAL_MIN}m, grade every {GRADE_INTERVAL_MIN}m)", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
