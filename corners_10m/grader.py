"""Auto-grader for logged First 10 Minutes Corners Under(1.5) picks using ESPN play-by-play."""

from __future__ import annotations

import datetime
import sources


def run_grade(days_back: int = 4) -> None:
    conn = sources.init_db()
    pending = conn.execute(
        "SELECT * FROM predictions WHERE status = 'PENDING' ORDER BY kickoff_utc ASC"
    ).fetchall()

    if not pending:
        print("No pending predictions to grade.")
        conn.close()
        return

    # Sync recent ESPN days
    sources.sync_espn_history(days_back=days_back)
    espn_rows = [dict(r) for r in conn.execute("SELECT * FROM espn_matches").fetchall()]

    settled = won = lost = 0
    now_iso = datetime.datetime.utcnow().isoformat(timespec="seconds") + "Z"

    for p in pending:
        m = sources.match_fixture(p["home"], p["away"], espn_rows)
        if not m:
            continue
        c10 = m["c10_total"]
        status = "WON" if c10 <= 1 else "LOST"
        conn.execute(
            """
            UPDATE predictions
            SET status = ?, actual_c10 = ?, actual_minutes = ?, settled_at = ?
            WHERE id = ?
            """,
            (status, c10, m["c10_minutes"], now_iso, p["id"]),
        )
        settled += 1
        if status == "WON":
            won += 1
        else:
            lost += 1
        print(
            f"  [{status:4s}] {p['home']} vs {p['away']} | U1.5 @ {p['u15_odds']:.2f} | "
            f"Actual 0-10m: {c10} [{m['c10_minutes'] or '-'}]"
        )

    conn.commit()

    # Print cumulative performance
    all_settled = conn.execute(
        "SELECT status, u15_odds, tier FROM predictions WHERE status IN ('WON', 'LOST')"
    ).fetchall()
    conn.close()

    print(f"\nSettled now: {settled} ({won}W - {lost}L)")
    if all_settled:
        tw = sum(1 for r in all_settled if r["status"] == "WON")
        tl = sum(1 for r in all_settled if r["status"] == "LOST")
        pnl = sum((r["u15_odds"] - 1.0) if r["status"] == "WON" else -1.0 for r in all_settled)
        print(
            f"Cumulative record: {tw}W - {tl}L ({100*tw/(tw+tl):.1f}%) | "
            f"Flat 1u PnL: {pnl:+.2f}u (ROI: {100*pnl/(tw+tl):+.1f}%)"
        )


if __name__ == "__main__":
    run_grade()
