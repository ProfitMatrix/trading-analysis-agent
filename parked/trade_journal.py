"""
Trade Journal / Coaching (Phase 5) — reads YOUR actual MT5 trade history and tells
you, in plain language, what you're doing wrong and how to fix it.

Two layers, same pattern as discover.py:
  1. DETERMINISTIC stats computed straight from your account's closed deals — win
     rate, expectancy in R, whether you used a stop-loss, whether you cut winners
     short, whether losses ran past the planned stop, revenge-trading frequency,
     performance by symbol/session/hold-time. No AI, no invented numbers.
  2. Claude reads those stats (not your raw 500+ trades) and writes the coaching —
     what you're doing right, what's costing you money, and one concrete fix per
     issue — deliberately in simple, non-jargon language.

Usage:
  python trade_journal.py                 # last 90 days
  python trade_journal.py 30               # last 30 days
"""
import os
import sys
import json
import webbrowser
from datetime import datetime, timedelta

import anthropic
import MetaTrader5 as mt5

from config import ANTHROPIC_API_KEY, CLAUDE_MODEL, REPORTS_DIR
from mt5_data import _ensure_init


def fetch_closed_trades(days: int = 90) -> list[dict]:
    """Reconstruct round-trip trades (entry + exit) from MT5 deal + order history.
    Only includes positions that both opened AND closed within the window."""
    if not _ensure_init():
        raise RuntimeError(
            f"MT5 terminal not reachable ({mt5.last_error()}). "
            "Is MetaTrader 5 running and logged in on this machine?"
        )

    frm = datetime.now() - timedelta(days=days)
    to = datetime.now()
    deals = mt5.history_deals_get(frm, to) or ()
    orders = mt5.history_orders_get(frm, to) or ()

    orders_by_pos: dict = {}
    for o in orders:
        orders_by_pos.setdefault(o.position_id, []).append(o)

    positions: dict = {}
    for d in deals:
        if d.entry not in (mt5.DEAL_ENTRY_IN, mt5.DEAL_ENTRY_OUT):
            continue
        if d.type not in (mt5.DEAL_TYPE_BUY, mt5.DEAL_TYPE_SELL):
            continue  # skip balance/credit/swap-only pseudo-deals
        positions.setdefault(d.position_id, {"symbol": d.symbol, "deals": []})
        positions[d.position_id]["deals"].append(d)

    trades = []
    for pid, p in positions.items():
        deals_sorted = sorted(p["deals"], key=lambda d: d.time)
        entry_deals = [d for d in deals_sorted if d.entry == mt5.DEAL_ENTRY_IN]
        exit_deals = [d for d in deals_sorted if d.entry == mt5.DEAL_ENTRY_OUT]
        if not entry_deals or not exit_deals:
            continue  # still open, or only one leg fell inside the window

        entry = entry_deals[0]
        last_exit = exit_deals[-1]
        direction = "buy" if entry.type == mt5.DEAL_TYPE_BUY else "sell"
        volume = sum(d.volume for d in entry_deals)
        profit = sum(d.profit + d.commission + d.swap for d in deals_sorted)

        ords = sorted(orders_by_pos.get(pid, []), key=lambda o: o.time_setup)
        planned_sl = ords[0].sl if ords and ords[0].sl else None
        planned_tp = ords[0].tp if ords and ords[0].tp else None

        entry_price, exit_price = entry.price, last_exit.price
        risk = abs(entry_price - planned_sl) if planned_sl else None
        r_multiple = None
        if risk:
            move = (exit_price - entry_price) if direction == "buy" else (entry_price - exit_price)
            r_multiple = round(move / risk, 2)
        planned_r = round(abs(planned_tp - entry_price) / risk, 2) if (risk and planned_tp) else None

        open_dt = datetime.fromtimestamp(entry.time)
        close_dt = datetime.fromtimestamp(last_exit.time)

        trades.append({
            "position_id": pid, "symbol": p["symbol"], "direction": direction, "volume": volume,
            "entry_price": entry_price, "exit_price": exit_price,
            "planned_sl": planned_sl, "planned_tp": planned_tp,
            "profit": round(profit, 2), "r_multiple": r_multiple, "planned_r": planned_r,
            "had_stop": planned_sl is not None,
            "open_time": open_dt.isoformat(timespec="minutes"),
            "close_time": close_dt.isoformat(timespec="minutes"),
            "hold_minutes": round((close_dt - open_dt).total_seconds() / 60, 1),
            "day_of_week": open_dt.strftime("%A"),
            "hour_of_day": open_dt.hour,
        })

    trades.sort(key=lambda t: t["close_time"])
    return trades


def analyze_trades(trades: list[dict]) -> dict:
    """Deterministic behavioral stats — no AI, same trades always give the same numbers."""
    if not trades:
        return {"n": 0}

    n = len(trades)
    wins = [t for t in trades if t["profit"] > 0]
    losses = [t for t in trades if t["profit"] <= 0]
    total_profit = round(sum(t["profit"] for t in trades), 2)
    gross_win = sum(t["profit"] for t in wins)
    gross_loss = abs(sum(t["profit"] for t in losses))

    r_trades = [t for t in trades if t["r_multiple"] is not None]
    avg_r = round(sum(t["r_multiple"] for t in r_trades) / len(r_trades), 2) if r_trades else None

    no_stop = [t for t in trades if not t["had_stop"]]

    # Cutting winners short: won, had a planned target, but banked well under half of it.
    cut_short = [t for t in wins if t["planned_r"] and t["r_multiple"] is not None
                 and t["r_multiple"] < t["planned_r"] * 0.5]

    # Losses worse than the planned 1R stop (stop widened, no stop, or slippage).
    blown_stops = [t for t in losses if t["r_multiple"] is not None and t["r_multiple"] < -1.3]

    # Revenge trading: reopened the same symbol within 30 min of a losing close.
    revenge = 0
    by_symbol: dict = {}
    for t in trades:
        by_symbol.setdefault(t["symbol"], []).append(t)
    for ts in by_symbol.values():
        ts_sorted = sorted(ts, key=lambda t: t["open_time"])
        for a, b in zip(ts_sorted, ts_sorted[1:]):
            if a["profit"] < 0:
                gap = (datetime.fromisoformat(b["open_time"]) - datetime.fromisoformat(a["close_time"]))
                if timedelta(0) <= gap <= timedelta(minutes=30):
                    revenge += 1

    def _bucket(ts):
        if not ts:
            return None
        w = sum(1 for t in ts if t["profit"] > 0)
        return {"n": len(ts), "win_rate_pct": round(w / len(ts) * 100, 1),
                "total_profit": round(sum(t["profit"] for t in ts), 2)}

    by_hold_time = {
        "scalp_under_1h":   _bucket([t for t in trades if t["hold_minutes"] <= 60]),
        "intraday_1_24h":   _bucket([t for t in trades if 60 < t["hold_minutes"] <= 1440]),
        "swing_over_24h":   _bucket([t for t in trades if t["hold_minutes"] > 1440]),
    }
    by_symbol_stats = {sym: _bucket(ts) for sym, ts in by_symbol.items()}

    return {
        "n": n,
        "win_rate_pct": round(len(wins) / n * 100, 1),
        "total_profit": total_profit,
        "profit_factor": round(gross_win / gross_loss, 2) if gross_loss else None,
        "avg_r_multiple": avg_r,
        "no_stop_loss_count": len(no_stop), "no_stop_loss_pct": round(len(no_stop) / n * 100, 1),
        "cut_winners_short_count": len(cut_short),
        "cut_winners_short_pct": round(len(cut_short) / len(wins) * 100, 1) if wins else 0,
        "blown_stop_count": len(blown_stops),
        "blown_stop_pct": round(len(blown_stops) / len(losses) * 100, 1) if losses else 0,
        "revenge_trade_count": revenge,
        "by_hold_time": by_hold_time,
        "by_symbol": by_symbol_stats,
        "worst_trades": sorted(trades, key=lambda t: t["profit"])[:5],
        "best_trades": sorted(trades, key=lambda t: -t["profit"])[:5],
    }


def coach_trades(stats: dict, days: int) -> dict:
    """Claude explains the deterministic stats in plain, non-jargon language."""
    if not ANTHROPIC_API_KEY or ANTHROPIC_API_KEY == "YOUR_ANTHROPIC_API_KEY_HERE":
        raise RuntimeError("ANTHROPIC_API_KEY not set — add it to C:\\TradingAgent\\.env.")
    if not stats.get("n"):
        raise ValueError(f"No closed trades found in the last {days} days.")

    prompt = f"""You are a blunt but supportive trading coach. Below are DETERMINISTIC stats
computed directly from this trader's own MetaTrader 5 account history over the last {days}
days — not invented, not modeled from a strategy. Explain everything in plain, simple
language a complete beginner could follow — no jargon, no acronyms without explaining them.

STATS:
{json.dumps(stats, indent=2, default=str)}

Respond in markdown with exactly these sections:

## What You're Doing Right
2-3 sentences — only say this if the stats actually support it. Don't invent praise.

## What You're Doing Wrong
The 3-4 biggest, most costly patterns in the stats above (e.g. trading with no stop-loss,
cutting winners short, stops running past plan, revenge trading, a specific symbol or
session that's a consistent loser). Cite the actual numbers for each. Order by how much
money each one is probably costing.

## How To Fix Each One
For every issue above, give one concrete, specific, doable rule — not "be more disciplined"
but something like "set your stop the moment you open the trade, before anything else" or
"if you lose on a symbol, don't touch it again for the rest of that session."

## Bottom Line
2-3 sentences: the single highest-leverage change to make first, and why it matters most.
"""
    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)
    response = client.messages.create(
        model=CLAUDE_MODEL, max_tokens=3000,
        messages=[{"role": "user", "content": prompt}],
    )
    return {
        "coaching": response.content[0].text,
        "model": CLAUDE_MODEL,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "input_tokens": response.usage.input_tokens,
        "output_tokens": response.usage.output_tokens,
    }


def _write_html(stats: dict, coaching: dict, days: int) -> str:
    import re
    import html as _html

    def _md_to_html(text: str) -> str:
        t = _html.escape(text)
        t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
        t = re.sub(r"^## (.+)$", r"<h2>\1</h2>", t, flags=re.MULTILINE)
        t = re.sub(r"^- (.+)$", r"<li>\1</li>", t, flags=re.MULTILINE)
        return t.replace("\n", "<br>")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = os.path.join(REPORTS_DIR, f"trade_journal_{ts}.html")

    stat_rows = "".join(
        f'<div class="stat"><div class="stat-lbl">{_html.escape(k)}</div><div class="stat-val">{v}</div></div>'
        for k, v in stats.items()
        if k not in ("by_hold_time", "by_symbol", "worst_trades", "best_trades")
    )

    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<title>Trade Journal — {days}d</title>
<style>
  body {{ background:#060d1a; color:#c8d6e8; font-family:'Segoe UI',system-ui,sans-serif; max-width:960px; margin:0 auto; padding:32px; line-height:1.7; }}
  h1 {{ color:#00d9ff; margin:0 0 4px; }}
  h2 {{ color:#a78bfa; font-size:1.05rem; margin:22px 0 8px; }}
  .meta {{ color:#526070; font-size:13px; margin-bottom:20px; border-bottom:1px solid #1a2d45; padding-bottom:16px; }}
  .stats-grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(180px,1fr)); gap:10px; margin-bottom:24px; }}
  .stat {{ background:#0d1626; border:1px solid #1a2d45; border-radius:8px; padding:10px 14px; }}
  .stat-lbl {{ font-size:.7rem; color:#526070; text-transform:uppercase; letter-spacing:.5px; }}
  .stat-val {{ font-size:1.1rem; font-weight:700; color:#fff; }}
  .coaching {{ font-size:15px; }}
  strong {{ color:#fff; }}
</style></head>
<body>
  <h1>Trade Journal</h1>
  <div class="meta">Last {days} days · {stats.get('n', 0)} closed trades · generated {datetime.now().strftime('%Y-%m-%d %H:%M')} · model {coaching.get('model','')}</div>
  <div class="stats-grid">{stat_rows}</div>
  <div class="coaching">{_md_to_html(coaching.get('coaching', ''))}</div>
</body></html>"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out


def run(days: int = 90, open_browser: bool = True) -> str:
    trades = fetch_closed_trades(days)
    stats = analyze_trades(trades)
    coaching = coach_trades(stats, days)
    out = _write_html(stats, coaching, days)
    if open_browser:
        webbrowser.open(f"file:///{out.replace(os.sep, '/')}")
    return out


if __name__ == "__main__":
    d = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    path = run(d)
    print(f"Saved: {path}")
