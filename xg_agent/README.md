# xG Value Agent (24/7 VPS Service)

Zero-dependency Python 3 service that runs **24/7** on any Linux VPS:
- **Scans** upcoming fixtures from `xgaura.com` every 60 minutes using the **Calibrated Bayesian Poisson** model (automatically activating league-level Bayesian shrinkage once 10+ matches settle per league).
- **Enriches** each qualifier with **live SportyBet NG odds** and tags picks as `VALUE` (`+EV ≥ 2%`), `LOW_ODDS`, or `NO_ODDS`.
- **Auto-grades** finished matches every 30 minutes using xGaura FT + HT scores and tracks real **Win Rate, PnL, and ROI** in SQLite (`data/xg_agent.db`).
- **Live Web Dashboard** at `http://<YOUR_VPS_IP>:8080` + JSON API (`/api/status`, `/api/picks`, `POST /api/scan`, `POST /api/grade`).

## Option 1 — Deploy with Docker (Recommended)

```bash
# Copy the xg_agent folder to your VPS, then:
cd xg_agent
docker compose up -d --build
docker compose logs -f
```

## Option 2 — Deploy Directly on Ubuntu/Debian VPS (systemd, no Docker)

```bash
sudo mkdir -p /opt/xg_agent/data
sudo cp db.py engine.py grader.py server.py /opt/xg_agent/
sudo cp xg-agent.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now xg-agent
sudo systemctl status xg-agent
```

## Local Test

```powershell
cd "c:\Users\ADEDIRE SOLOMON\Downloads\transfer\xg_agent"
python server.py
# Open http://localhost:8080
```
