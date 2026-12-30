"""
Detects current market status for equities, forex, and crypto.
Uses zoneinfo (built-in Python 3.9+) — no extra dependencies.
"""

from datetime import datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
UTC = ZoneInfo("UTC")

# US federal holidays (simplified — major ones)
_US_HOLIDAYS_2026 = {
    (1,  1),   # New Year's Day
    (1, 19),   # MLK Day
    (2, 16),   # Presidents' Day
    (4,  3),   # Good Friday
    (5, 25),   # Memorial Day
    (6, 19),   # Juneteenth
    (7,  3),   # Independence Day (observed)
    (9,  7),   # Labor Day
    (11,26),   # Thanksgiving
    (12,25),   # Christmas
}

def _is_us_holiday(dt: datetime) -> bool:
    return (dt.month, dt.day) in _US_HOLIDAYS_2026


def get_market_status() -> dict:
    now_et  = datetime.now(ET)
    now_utc = datetime.now(UTC)
    weekday = now_et.weekday()   # 0=Mon … 6=Sun
    t       = now_et.time()

    # ── US Equities ──────────────────────────────────────────────────────────
    us = _us_equity_status(now_et, weekday, t)

    # ── Forex ────────────────────────────────────────────────────────────────
    fx = _forex_status(weekday, t)

    # ── Crypto (always open) ─────────────────────────────────────────────────
    crypto = {"status": "OPEN", "note": "24/7 — no session gaps"}

    # ── Active forex sessions ────────────────────────────────────────────────
    sessions = _active_forex_sessions(now_utc)

    return {
        "timestamp":   now_et.strftime("%A, %B %d %Y  %I:%M %p ET"),
        "us_equities": us,
        "forex":       fx,
        "crypto":      crypto,
        "sessions":    sessions,
    }


def _us_equity_status(now_et: datetime, weekday: int, t: time) -> dict:
    pre_open   = time(4,  0)
    mkt_open   = time(9, 30)
    mkt_close  = time(16,  0)
    after_close= time(20,  0)

    if weekday >= 5 or _is_us_holiday(now_et):
        next_open = _next_us_open(now_et)
        return {
            "status":     "CLOSED",
            "reason":     "Weekend" if weekday >= 5 else "Holiday",
            "next_open":  next_open,
            "phase":      "closed",
            "note":       f"Market closed. Next open: {next_open}",
        }

    if t < pre_open:
        return {
            "status":    "CLOSED",
            "reason":    "Outside extended hours",
            "next_open": now_et.strftime("%A") + " Pre-market opens 4:00 AM ET",
            "phase":     "closed",
            "note":      "Market closed. Pre-market opens at 4:00 AM ET.",
        }
    if pre_open <= t < mkt_open:
        mins = int((datetime.combine(now_et.date(), mkt_open) - datetime.combine(now_et.date(), t)).seconds / 60)
        return {
            "status":     "PRE-MARKET",
            "reason":     "Extended hours trading",
            "opens_in":   f"{mins} minutes",
            "phase":      "premarket",
            "note":       f"Pre-market session. Regular market opens in {mins} min (9:30 AM ET).",
        }
    if mkt_open <= t < mkt_close:
        mins = int((datetime.combine(now_et.date(), mkt_close) - datetime.combine(now_et.date(), t)).seconds / 60)
        return {
            "status":    "OPEN",
            "reason":    "Regular trading hours",
            "closes_in": f"{mins} minutes",
            "phase":     "open",
            "note":      f"Market is OPEN. Closes in {mins} min (4:00 PM ET).",
        }
    if mkt_close <= t < after_close:
        return {
            "status":  "AFTER-HOURS",
            "reason":  "Extended hours trading",
            "phase":   "afterhours",
            "note":    "After-hours session. Regular market closed at 4:00 PM ET.",
        }

    next_open = _next_us_open(now_et)
    return {
        "status":    "CLOSED",
        "reason":    "After extended hours",
        "next_open": next_open,
        "phase":     "closed",
        "note":      f"Market closed. Next open: {next_open}",
    }


def _forex_status(weekday: int, t: time) -> dict:
    # Forex closed Fri 5 PM ET → Sun 5 PM ET
    fri_close = time(17, 0)
    sun_open  = time(17, 0)

    if weekday == 4 and t >= fri_close:
        return {"status": "CLOSED", "note": "Forex closed for the weekend (reopens Sun 5 PM ET)."}
    if weekday == 5:
        return {"status": "CLOSED", "note": "Forex closed — Saturday."}
    if weekday == 6 and t < sun_open:
        return {"status": "CLOSED", "note": "Forex closed. Opens Sunday 5 PM ET."}

    return {"status": "OPEN", "note": "Forex is open (Mon–Fri 5 PM ET cycle)."}


def _active_forex_sessions(now_utc: datetime) -> list:
    """Returns list of currently active major forex trading sessions."""
    h = now_utc.hour
    active = []
    # Approximate UTC windows
    if 21 <= h or h < 6:    active.append("Sydney")
    if 23 <= h or h < 8:    active.append("Tokyo")
    if 7  <= h < 16:         active.append("London")
    if 12 <= h < 21:         active.append("New York")
    if not active:           active.append("Inter-session (low liquidity)")
    return active


def _next_us_open(now_et: datetime) -> str:
    d = now_et.date() + timedelta(days=1)
    for _ in range(10):
        if d.weekday() < 5 and not _is_us_holiday(datetime(d.year, d.month, d.day)):
            return datetime(d.year, d.month, d.day, 9, 30).strftime("%A %b %d at 9:30 AM ET")
        d += timedelta(days=1)
    return "Next business day at 9:30 AM ET"


def market_status_summary(status: dict) -> str:
    """Plain-text block to embed in prompts."""
    us  = status["us_equities"]
    fx  = status["forex"]
    cr  = status["crypto"]
    ses = status["sessions"]

    lines = [
        f"MARKET STATUS  ({status['timestamp']})",
        f"  US Equities : {us['status']}  — {us.get('note','')}",
        f"  Forex       : {fx['status']}  — {fx.get('note','')}",
        f"  Crypto      : {cr['status']}  — {cr.get('note','')}",
        f"  Active FX Sessions: {', '.join(ses)}",
    ]

    phase = us.get("phase","")
    if phase in ("closed", "afterhours"):
        lines += [
            "",
            ">> Market is CLOSED. Analysis should cover:",
            "   1. What the closing data signals (momentum, key levels tested, volume)",
            "   2. Pre-open watchlist — specific price levels and conditions to monitor",
            "   3. Action recommendation per pair at open:",
            "      BUY AT OPEN | SELL AT OPEN | WAIT FOR PULLBACK | WAIT FOR EVENT | STAY AWAY",
            "   4. Any overnight/pre-market risk events (earnings, econ data, geopolitical)",
        ]
    elif phase == "premarket":
        lines += [
            "",
            ">> PRE-MARKET session active. Analysis should cover:",
            "   1. Pre-market price action vs prior close",
            "   2. Whether pre-market move is likely to hold or fade at open",
            "   3. Action recommendation: buy pre-market / wait for open / fade the move / avoid",
        ]
    elif phase == "open":
        lines += [
            "",
            ">> Market is OPEN. Provide real-time entry signals and live trade management.",
        ]

    return "\n".join(lines)
