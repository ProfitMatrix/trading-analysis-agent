"""
Telegram signal alerts (Phase: notifications).

Best-effort, deterministic — no AI call. Whenever the pipeline's own
signal_score.py flags a pair as "Strong Buy"/"Strong Sell"
(score >= config.SIGNAL_ALERT_SCORE_THRESHOLD with a real direction), post ONE
consolidated message to the configured Telegram chat/channel. Never raises —
a failed send should not fail the report run (same best-effort pattern as
cloud_upload.py).
"""
import csv
import os
from datetime import datetime

import requests

from config import (
    TELEGRAM_BOT_TOKEN, TELEGRAM_CHAT_ID, SIGNAL_ALERT_SCORE_THRESHOLD, BASE_DIR,
)
from report_generator import BRAND_NAME

_API_URL  = "https://api.telegram.org/bot{token}/sendMessage"
_SENT_LOG = os.path.join(BASE_DIR, "logs", "telegram_alerts_sent.csv")


def send_message(text: str) -> bool:
    """Raw send — raises on failure so notify_high_probability can decide how
    to handle it. Not used directly outside this module in the normal flow."""
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    resp = requests.post(
        _API_URL.format(token=TELEGRAM_BOT_TOKEN),
        json={
            "chat_id": TELEGRAM_CHAT_ID, "text": text, "parse_mode": "HTML",
            "disable_web_page_preview": True,
        },
        timeout=15,
    )
    resp.raise_for_status()
    return True


def _already_sent_today(pairs: list) -> set:
    """(symbol, direction) pairs already alerted today — same dedup technique
    as live_setups.py::log_signals, keyed by date instead of entry_ts."""
    if not os.path.exists(_SENT_LOG):
        return set()
    today = datetime.now().strftime("%Y-%m-%d")
    sent = set()
    with open(_SENT_LOG, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row.get("date") == today:
                sent.add((row["pair"], row["direction"]))
    return sent


def _log_sent(rows: list):
    os.makedirs(os.path.dirname(_SENT_LOG), exist_ok=True)
    need_header = (not os.path.exists(_SENT_LOG)) or os.path.getsize(_SENT_LOG) == 0
    with open(_SENT_LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["date", "run_ts", "pair", "direction", "score"])
        if need_header:
            w.writeheader()
        w.writerows(rows)


def _best_setup_for(pair: str, live_setups: list):
    cands = [s for s in (live_setups or []) if s.get("pair") == pair]
    if not cands:
        return None
    def rank(s):
        st = s.get("stats") or {}
        return (0 if st.get("oos_survivor") else 1, -(st.get("expectancy_r") or -999))
    return sorted(cands, key=rank)[0]


def notify_high_probability(signal_scores: dict, live_setups: list = None) -> int:
    """Post ONE consolidated Telegram message for every pair scoring >= the
    configured threshold with a real direction, skipping pairs already
    alerted today. Never raises. Returns how many pairs were included in the
    sent message (0 if nothing qualified, nothing configured, or send failed).
    """
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return 0
    try:
        qualifying = [
            s for s in (signal_scores or {}).values()
            if s.get("score", 0) >= SIGNAL_ALERT_SCORE_THRESHOLD
            and s.get("direction") in ("long", "short")
        ]
        if not qualifying:
            return 0
        already = _already_sent_today(qualifying)
        fresh = [s for s in qualifying if (s["symbol"], s["direction"]) not in already]
        if not fresh:
            return 0

        lines = [f"\U0001F3AF <b>{BRAND_NAME} — HIGH-PROBABILITY SETUPS</b>", ""]
        for s in sorted(fresh, key=lambda x: -x["score"]):
            arrow = "\U0001F7E2 LONG" if s["direction"] == "long" else "\U0001F534 SHORT"
            lines.append(f"<b>{s['symbol']}</b> — {arrow} · Score {s['score']}/100 ({s['label']})")
            setup = _best_setup_for(s["symbol"], live_setups)
            if setup:
                st = setup.get("stats") or {}
                if st.get("oos_survivor"):
                    edge = f"OOS survived, exp {st['expectancy_r']:+.2f}R"
                elif st.get("oos_tested"):
                    edge = "OOS failed — curve-fit risk"
                else:
                    edge = "unproven / no sample"
                tgt = setup.get("zone_to_zone_target")
                lines.append(f"  Setup: {setup['setup']} ({setup['tf'].upper()}) — {edge}")
                lines.append(
                    f"  Entry {setup['entry']:.6g} | Stop {setup['stop']:.6g}"
                    + (f" | Target {tgt:.6g}" if tgt is not None else "")
                )
            lines.append("")
        lines.append("Not financial advice. Manage your risk.")

        send_message("\n".join(lines))
        today = datetime.now().strftime("%Y-%m-%d")
        _log_sent([
            {"date": today, "run_ts": datetime.now().isoformat(timespec="seconds"),
             "pair": s["symbol"], "direction": s["direction"], "score": s["score"]}
            for s in fresh
        ])
        print(f"  Telegram: sent alert for {len(fresh)} pair(s)")
        return len(fresh)
    except Exception as e:
        print(f"  Telegram notify failed: {e}")
        return 0
