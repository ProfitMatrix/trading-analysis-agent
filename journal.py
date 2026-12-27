"""
Trading journal + coaching report from your real MT5 history.

Two layers (same pattern as the daily report):
  1. DETERMINISTIC numbers straight from the broker's deal history. No AI, no
     invented figures:
       - every closed position rebuilt as a round trip (entry, exit, lots, P/L)
       - scale-ins grouped into ONE "trade" (same symbol and side, each new entry
         opened before the previous one closed or within 5 minutes)
       - risk as % of the balance AT THE TIME (balance rebuilt backwards from now)
       - stop usage, session (Asia / London / New York), hold time, day of week
       - revenge entries (same symbol within 15 min of a losing close)
       - each trade checked against what the daily report said before it
         (with the plan / against the plan / no plan)
  2. Claude reads those numbers plus your strategy rules and writes the critique.

Read-only: nothing here sends or changes an order.

    python journal.py          # last 30 days
    python journal.py 90       # last 90 days
    python journal.py all      # full history: overall vs last 30 days, month by month, sizing model
"""
import glob
import html
import json
import os
import re
import sys
import webbrowser
from collections import defaultdict
from datetime import datetime, timedelta, timezone

import MetaTrader5 as mt5

import config
from config import MT5_SYMBOL_MAP, REPORTS_DIR
from mt5_data import _ensure_init, _server_offset_hours, usd_per_point

_REVERSE = {v.upper(): k for k, v in MT5_SYMBOL_MAP.items()}
JOURNAL_MODEL = os.environ.get("JOURNAL_MODEL", "claude-opus-5-5")
SCALE_IN_GAP_MIN = 5
REVENGE_MIN = 15


def _tv(sym: str) -> str:
    return _REVERSE.get(sym.upper(), sym.upper())


def _session(utc_hour: int) -> str:
    if 7 <= utc_hour < 12:
        return "London"
    if 12 <= utc_hour < 21:
        return "New York"
    return "Asia / off-hours"


# ── 1. Rebuild positions ─────────────────────────────────────────────────────

def fetch(days: int) -> dict:
    if not _ensure_init():
        raise RuntimeError(f"MT5 terminal not reachable ({mt5.last_error()}). Open MetaTrader 5 and log in.")
    acc = mt5.account_info()
    tick = mt5.symbol_info_tick("XAUUSD") or next(
        (mt5.symbol_info_tick(s.name) for s in (mt5.symbols_get() or [])[:20] if mt5.symbol_info_tick(s.name)), None)
    offset_h = _server_offset_hours(tick) if tick else 0

    # Deal times are broker server time; widen the window and convert to real UTC.
    deals = mt5.history_deals_get(datetime.now() - timedelta(days=days + 2), datetime.now() + timedelta(days=2)) or ()
    orders = mt5.history_orders_get(datetime.now() - timedelta(days=days + 2), datetime.now() + timedelta(days=2)) or ()
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)

    def utc(t):
        return datetime.fromtimestamp(t - offset_h * 3600, tz=timezone.utc)

    # Balance at any moment = balance now minus every cash change after it.
    cash = sorted(((utc(d.time), d.profit + d.commission + d.swap) for d in deals), key=lambda x: x[0])

    def balance_at(when):
        return acc.balance - sum(v for t, v in cash if t > when)

    first_sl = {}
    for o in sorted(orders, key=lambda o: o.time_setup):
        if o.position_id and o.sl and o.position_id not in first_sl:
            first_sl[o.position_id] = o.sl

    legs = defaultdict(list)
    for d in deals:
        if d.type in (0, 1) and d.symbol:
            legs[d.position_id].append(d)

    positions = []
    per_point_cache = {}
    for pid, ds in legs.items():
        ins = [d for d in ds if d.entry == 0]
        outs = [d for d in ds if d.entry in (1, 3)]
        if not ins or not outs:
            continue
        opened, closed = utc(min(d.time for d in ins)), utc(max(d.time for d in outs))
        if opened < cutoff:
            continue
        side = "long" if ins[0].type == 0 else "short"
        lots = sum(d.volume for d in ins)
        entry = sum(d.price * d.volume for d in ins) / lots
        exit_ = sum(d.price * d.volume for d in outs) / sum(d.volume for d in outs)
        sl = first_sl.get(pid) or next((float(m.group(1)) for d in outs
                                         if (m := re.search(r"\[sl ([\d.]+)\]", d.comment or ""))), None)
        info = mt5.symbol_info(ins[0].symbol)
        per_point = per_point_cache.setdefault(ins[0].symbol, usd_per_point(ins[0].symbol))
        pnl = sum(d.profit + d.commission + d.swap for d in ds)
        bal = balance_at(opened)
        risk_cash = abs(entry - sl) * per_point * lots if (sl and per_point) else None
        positions.append({
            "id": pid, "symbol": _tv(ins[0].symbol), "side": side, "lots": round(lots, 2),
            "entry": round(entry, 5), "exit": round(exit_, 5), "sl": sl, "pnl": round(pnl, 2),
            "opened": opened, "closed": closed, "hold_min": round((closed - opened).total_seconds() / 60, 1),
            "balance_before": round(bal, 2),
            "risk_pct": round(risk_cash / bal * 100, 2) if (risk_cash and bal > 0) else None,
            "pnl_pct": round(pnl / bal * 100, 2) if bal > 0 else None,
            "stop_hit": any("[sl" in (d.comment or "") for d in outs),
            "tp_hit": any("[tp" in (d.comment or "") for d in outs),
        })
    positions.sort(key=lambda p: p["opened"])
    funding = [(utc(d.time).date().isoformat(), round(d.profit, 2)) for d in deals
               if d.type == 2 and utc(d.time) >= cutoff]
    return {"account": {"balance": acc.balance, "equity": acc.equity, "currency": acc.currency,
                        "leverage": acc.leverage,
                        "deposits_in_period": round(sum(v for _, v in funding if v > 0), 2),
                        "withdrawals_in_period": round(sum(v for _, v in funding if v < 0), 2),
                        "funding_events": funding},
            "positions": positions, "offset_h": offset_h}


def group_trades(positions: list) -> list:
    """Scale-ins -> one trade: same symbol/side, opened before the last leg closed or within the gap."""
    trades = []
    for p in positions:
        t = trades[-1] if trades else None
        if (t and t["symbol"] == p["symbol"] and t["side"] == p["side"]
                and p["opened"] <= max(t["last_close"], t["last_open"] + timedelta(minutes=SCALE_IN_GAP_MIN))):
            t["legs"].append(p)
            t["last_open"] = p["opened"]
            t["last_close"] = max(t["last_close"], p["closed"])
        else:
            trades.append({"symbol": p["symbol"], "side": p["side"], "legs": [p],
                           "last_open": p["opened"], "last_close": p["closed"]})
    out = []
    for t in trades:
        legs = t["legs"]
        lots = sum(l["lots"] for l in legs)
        pnl = sum(l["pnl"] for l in legs)
        bal = legs[0]["balance_before"]
        risks = [l["risk_pct"] for l in legs]
        out.append({
            "symbol": t["symbol"], "side": t["side"], "entries": len(legs), "lots": round(lots, 2),
            "avg_entry": round(sum(l["entry"] * l["lots"] for l in legs) / lots, 2),
            "avg_exit": round(sum(l["exit"] * l["lots"] for l in legs) / lots, 2),
            "first_entry": legs[0]["entry"], "last_entry": legs[-1]["entry"],
            "pnl": round(pnl, 2), "pnl_pct": round(pnl / bal * 100, 2) if bal > 0 else None,
            "balance_before": bal,
            "risk_pct": round(sum(risks), 2) if all(r is not None for r in risks) else None,
            "stops_set": sum(1 for l in legs if l["sl"]), "stops_hit": sum(1 for l in legs if l["stop_hit"]),
            "opened": legs[0]["opened"], "closed": t["last_close"],
            "hold_min": round((t["last_close"] - legs[0]["opened"]).total_seconds() / 60, 1),
            "session": _session(legs[0]["opened"].hour),
            # adding to a loser: a later entry worse than the first (higher for shorts' favour = lower)
            "added_to_loser": len(legs) > 1 and any(
                (l["entry"] < legs[0]["entry"]) if t["side"] == "long" else (l["entry"] > legs[0]["entry"])
                for l in legs[1:]) and pnl < 0,
        })
    return out


# ── 2. What did the report say beforehand? ───────────────────────────────────

def _snapshots() -> list:
    snaps = []
    for p in glob.glob(os.path.join(REPORTS_DIR, "snapshots", "*.json")):
        try:
            s = json.load(open(p, encoding="utf-8"))
            ts = datetime.fromisoformat(s["timestamp"])
            ts = ts.astimezone(timezone.utc) if ts.tzinfo else ts.replace(tzinfo=datetime.now().astimezone().tzinfo).astimezone(timezone.utc)
            snaps.append((ts, s))
        except Exception:
            continue
    return sorted(snaps, key=lambda x: x[0])


def tag_vs_report(trades: list) -> None:
    snaps = _snapshots()
    for t in trades:
        t["vs_report"], t["report_plan"] = "no report", None
        prior = [s for ts, s in snaps if ts <= t["opened"] and t["opened"] - ts <= timedelta(hours=24)]
        plan = None
        for s in reversed(prior):
            plan = next((p for p in (s.get("plans") or []) if p.get("symbol") == t["symbol"]), None)
            if plan:
                break
        if not plan:
            continue
        t["report_plan"] = {k: plan.get(k) for k in ("dir", "status", "entry", "stop", "tp1")}
        if not plan.get("dir"):
            t["vs_report"] = "report said no trade"
        elif plan["dir"] == t["side"]:
            near = plan.get("entry") and plan.get("stop") and \
                abs(t["first_entry"] - plan["entry"]) <= 0.35 * abs(plan["entry"] - plan["stop"])
            t["vs_report"] = "with plan, at the level" if near else "with plan, off the level"
        else:
            t["vs_report"] = "AGAINST the plan"


# ── 3. Stats ────────────────────────────────────────────────────────────────

def stats(trades: list, positions: list, account: dict) -> dict:
    if not trades:
        return {"trades": 0}
    wins = [t for t in trades if t["pnl"] > 0]
    losses = [t for t in trades if t["pnl"] <= 0]
    gw, gl = sum(t["pnl"] for t in wins), abs(sum(t["pnl"] for t in losses))

    def bucket(ts):
        if not ts:
            return None
        w = sum(1 for t in ts if t["pnl"] > 0)
        return {"trades": len(ts), "win_rate_pct": round(w / len(ts) * 100), "net": round(sum(t["pnl"] for t in ts), 2)}

    def group(key):
        g = defaultdict(list)
        for t in trades:
            g[key(t)].append(t)
        return {k: bucket(v) for k, v in sorted(g.items(), key=lambda kv: str(kv[0]))}

    revenge = 0
    for a, b in zip(trades, trades[1:]):
        if a["pnl"] < 0 and a["symbol"] == b["symbol"] and \
                timedelta(0) <= b["opened"] - a["closed"] <= timedelta(minutes=REVENGE_MIN):
            revenge += 1

    days = defaultdict(list)
    for t in trades:
        days[t["opened"].date().isoformat()].append(t)
    daily = {d: {"trades": len(v), "net": round(sum(t["pnl"] for t in v), 2)} for d, v in sorted(days.items())}

    risks = [t["risk_pct"] for t in trades if t["risk_pct"] is not None]
    return {
        "account_now": account,
        "trades": len(trades), "positions_opened": len(positions),
        "avg_entries_per_trade": round(len(positions) / len(trades), 1),
        "net": round(sum(t["pnl"] for t in trades), 2),
        "win_rate_pct": round(len(wins) / len(trades) * 100, 1),
        "avg_win": round(gw / len(wins), 2) if wins else 0,
        "avg_loss": round(-gl / len(losses), 2) if losses else 0,
        "profit_factor": round(gw / gl, 2) if gl else None,
        "expectancy_per_trade": round(sum(t["pnl"] for t in trades) / len(trades), 2),
        "biggest_win": max(trades, key=lambda t: t["pnl"])["pnl"],
        "biggest_loss": min(trades, key=lambda t: t["pnl"])["pnl"],
        "biggest_loss_pct_of_account": min((t["pnl_pct"] for t in trades if t["pnl_pct"] is not None), default=None),
        "legs_without_stop_at_entry_pct": round(sum(1 for p in positions if not p["sl"]) / len(positions) * 100, 1),
        "avg_risk_pct_when_stop_set": round(sum(risks) / len(risks), 2) if risks else None,
        "trades_over_2pct_risk": sum(1 for r in risks if r > 2),
        "revenge_entries": revenge,
        "added_to_losers": sum(1 for t in trades if t["added_to_loser"]),
        "trades_per_active_day": round(len(trades) / len(days), 1),
        "busiest_day": max(daily.items(), key=lambda kv: kv[1]["trades"]),
        "by_side": group(lambda t: t["side"]),
        "by_symbol": group(lambda t: t["symbol"]),
        "by_session": group(lambda t: t["session"]),
        "by_hold": group(lambda t: "under 15 min" if t["hold_min"] < 15 else "15-60 min" if t["hold_min"] < 60
                         else "1-4 h" if t["hold_min"] < 240 else "over 4 h"),
        "by_weekday": group(lambda t: t["opened"].strftime("%a")),
        "by_entries": group(lambda t: "1 entry" if t["entries"] == 1 else "2-3 entries" if t["entries"] <= 3
                            else "4+ entries"),
        "vs_report": group(lambda t: t["vs_report"]),
        "daily": daily,
        **_drawdown(trades),
    }


def _drawdown(trades: list) -> dict:
    """Worst peak-to-trough on realised P/L (in money and % of the balance at the peak),
    and the longest losing streak."""
    run = peak = 0.0
    peak_bal = trades[0]["balance_before"] if trades else None
    worst, worst_pct = 0.0, 0.0
    streak = longest = 0
    for t in trades:
        run += t["pnl"]
        bal_after = t["balance_before"] + t["pnl"]
        if run >= peak:
            peak, peak_bal = run, bal_after
        dd = run - peak
        if dd < worst:
            worst = dd
            worst_pct = dd / peak_bal * 100 if peak_bal and peak_bal > 0 else worst_pct
        streak = streak + 1 if t["pnl"] <= 0 else 0
        longest = max(longest, streak)
    return {"max_drawdown": round(worst, 2), "max_drawdown_pct": round(worst_pct, 1),
            "longest_losing_streak": longest}


# ── 3b. Full history: overall vs recent, month by month ─────────────────────

RECENT_DAYS = 30


def _month_row(ts: list, ps: list) -> dict:
    losses = [t["pnl_pct"] for t in ts if t["pnl"] < 0 and t["pnl_pct"] is not None]
    return {
        "trades": len(ts), "entries": len(ps),
        "net": round(sum(t["pnl"] for t in ts), 2),
        "win_rate_pct": round(sum(1 for t in ts if t["pnl"] > 0) / len(ts) * 100) if ts else None,
        "entries_per_trade": round(len(ps) / len(ts), 1) if ts else None,
        "added_to_losers": sum(1 for t in ts if t["added_to_loser"]),
        "added_to_losers_cost": round(sum(t["pnl"] for t in ts if t["added_to_loser"]), 2),
        "avg_loss_pct_of_account": round(sum(losses) / len(losses), 1) if losses else None,
        "worst_loss_pct_of_account": min(losses) if losses else None,
        "under_15min_share_pct": round(sum(1 for t in ts if t["hold_min"] < 15) / len(ts) * 100) if ts else None,
        "longs_net": round(sum(t["pnl"] for t in ts if t["side"] == "long"), 2),
        "shorts_net": round(sum(t["pnl"] for t in ts if t["side"] == "short"), 2),
        "against_report": sum(1 for t in ts if t["vs_report"] == "AGAINST the plan"),
        "no_stop_at_entry_pct": round(sum(1 for p in ps if not p["sl"]) / len(ps) * 100) if ps else None,
    }


def history_stats(trades: list, positions: list, account: dict) -> dict:
    cut = datetime.now(timezone.utc) - timedelta(days=RECENT_DAYS)
    rec_t = [t for t in trades if t["opened"] >= cut]
    old_t = [t for t in trades if t["opened"] < cut]
    rec_p = [p for p in positions if p["opened"] >= cut]
    old_p = [p for p in positions if p["opened"] < cut]
    months = defaultdict(lambda: ([], []))
    for t in trades:
        months[t["opened"].strftime("%Y-%m")][0].append(t)
    for p in positions:
        months[p["opened"].strftime("%Y-%m")][1].append(p)
    # Stop distances the trader actually used (points), to ground a sizing model in real behaviour.
    dists = sorted(abs(p["entry"] - p["sl"]) for p in positions if p["sl"])
    lots = sorted(p["lots"] for p in positions)
    return {
        "account_now": account,
        "first_trade": trades[0]["opened"].date().isoformat(),
        "all_time": stats(trades, positions, account),
        "before_last_30d": stats(old_t, old_p, account) if old_t else None,
        "last_30d": stats(rec_t, rec_p, account) if rec_t else None,
        "by_month": {m: _month_row(*v) for m, v in sorted(months.items())},
        "behaviour": {
            "stop_distance_points_when_set": {
                "n": len(dists), "median": dists[len(dists) // 2] if dists else None,
                "p25": dists[len(dists) // 4] if dists else None, "p75": dists[3 * len(dists) // 4] if dists else None},
            "lot_size_per_entry": {"min": lots[0], "median": lots[len(lots) // 2], "max": lots[-1]} if lots else None,
        },
    }


# ── 4. Critique (Claude) ─────────────────────────────────────────────────────

def critique(st: dict, trades: list, days: int) -> str:
    from analyzer import generate
    from strategy_loader import load_strategy

    recent = [{k: (v.isoformat(timespec="minutes") if isinstance(v, datetime) else v) for k, v in t.items()}
              for t in trades[-60:]]
    prompt = f"""You are this trader's coach. Be honest and specific, warm but not soft. Plain language,
short sentences, no jargon without a one-line explanation. Every claim must cite a number from the data
below. Do not invent trades, numbers or patterns that are not in the data.

The trader's own written rules (their strategy) are at the end. Judge them against THEIR rules first
(graded setups, sizing, stops, entries at levels), then against general risk discipline.

PERIOD: last {days} days. Times are UTC. A "trade" groups scale-in entries on the same symbol and side.
"vs_report" compares each trade with the daily report's plan from before the trade.
STOP DATA CAVEAT: MT5 history only records a stop that was set ON the entry order. A stop dragged on
afterwards is invisible until it is hit ("stops_hit"). So "no stop at entry" may overstate missing stops,
and risk % is only known for legs with a stop at entry. Say this plainly; don't call it "no stop at all".

STATS:
{json.dumps(st, indent=1, default=str)}

MOST RECENT TRADES (up to 60):
{json.dumps(recent, indent=1, default=str)}

Write markdown with exactly these sections:

## The Scoreboard
3-4 lines: net result in money and as % of the account, win rate, average win vs average loss, profit factor.

## What's Working
Only what the numbers support. Name the sessions, sides, symbols or habits that make money.

## What's Costing You
The 3-5 most expensive patterns, biggest first. For each: the pattern, the numbers, and roughly what it cost.
Cover sizing vs the account (risk % per trade), stops, scale-ins/adding to losers, revenge entries,
trading against the report's bias, and over-trading, if the data shows them.

## Rules For Next Week
One concrete rule per problem above, written so it can be checked yes/no (e.g. "Max 3 entries per idea";
"No new entry for 30 minutes after a losing close"). Tie each to the trader's own strategy where it applies.

## The One Thing
2-3 sentences: the single change worth the most money, and why.

THE TRADER'S STRATEGY RULES:
{load_strategy()}
"""
    text, backend, model_id, _, _ = generate(prompt, [], JOURNAL_MODEL, 4000)
    return text, f"{model_id} via {backend}"


# ── 5. HTML ─────────────────────────────────────────────────────────────────

def _md(text: str) -> str:
    t = html.escape(text)
    t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
    t = re.sub(r"^## (.+)$", r"<h2>\1</h2>", t, flags=re.MULTILINE)
    t = re.sub(r"^[-*] (.+)$", r"<li>\1</li>", t, flags=re.MULTILINE)
    return t.replace("\n\n", "<br><br>").replace("\n", "<br>")


def _tbl(title: str, data: dict) -> str:
    rows = "".join(f"<tr><td>{html.escape(str(k))}</td><td>{v['trades']}</td><td>{v['win_rate_pct']}%</td>"
                   f"<td class='{'pos' if v['net'] >= 0 else 'neg'}'>{v['net']:+.2f}</td></tr>"
                   for k, v in data.items() if v)
    return (f"<div class='card'><h3>{html.escape(title)}</h3><table><tr><th></th><th>Trades</th><th>Win</th>"
            f"<th>Net</th></tr>{rows}</table></div>")


def write_html(st: dict, trades: list, text: str, model: str, days: int, return_doc: bool = False) -> str:
    cur = st["account_now"]["currency"]
    tiles = [("Net", f"{st['net']:+.2f} {cur}"), ("Trades", st["trades"]), ("Win rate", f"{st['win_rate_pct']}%"),
             ("Avg win / loss", f"{st['avg_win']:+.2f} / {st['avg_loss']:+.2f}"),
             ("Profit factor", st["profit_factor"]), ("Entries per trade", st["avg_entries_per_trade"]),
             ("No stop at entry", f"{st['legs_without_stop_at_entry_pct']}%"),
             ("Avg risk (stop set)", f"{st['avg_risk_pct_when_stop_set']}%" if st["avg_risk_pct_when_stop_set"] is not None else "n/a"),
             ("Biggest loss", f"{st['biggest_loss']:+.2f} ({st['biggest_loss_pct_of_account']}%)"),
             ("Revenge entries", st["revenge_entries"]), ("Added to losers", st["added_to_losers"]),
             ("Balance now", f"{st['account_now']['balance']:.2f} {cur}")]
    tiles_html = "".join(f"<div class='tile'><div class='lbl'>{html.escape(k)}</div><div class='val'>{html.escape(str(v))}</div></div>"
                         for k, v in tiles)
    tables = "".join(_tbl(t, st[k]) for t, k in (("By report bias", "vs_report"), ("By session (UTC)", "by_session"),
                                                 ("By side", "by_side"), ("By hold time", "by_hold"),
                                                 ("By entries per idea", "by_entries"), ("By symbol", "by_symbol"),
                                                 ("By weekday", "by_weekday")))
    rows = "".join(
        f"<tr><td>{t['opened'].strftime('%m-%d %H:%M')}</td><td>{t['symbol']}</td><td>{t['side']}</td>"
        f"<td>{t['entries']}</td><td>{t['lots']}</td><td>{t['avg_entry']}</td><td>{t['avg_exit']}</td>"
        f"<td>{t['stops_set']}/{t['entries']}</td><td>{t['risk_pct'] if t['risk_pct'] is not None else '-'}</td>"
        f"<td>{t['hold_min']:.0f}m</td><td>{html.escape(t['vs_report'])}</td>"
        f"<td class='{'pos' if t['pnl'] >= 0 else 'neg'}'>{t['pnl']:+.2f}</td></tr>"
        for t in reversed(trades))
    os.makedirs(REPORTS_DIR, exist_ok=True)
    out = os.path.join(REPORTS_DIR, f"journal_{datetime.now():%Y%m%d_%H%M%S}.html")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Trading Journal - last {days} days</title>
<style>
body{{background:#161210;color:#F2E8D5;font-family:Inter,'Segoe UI',system-ui,sans-serif;max-width:1180px;margin:0 auto;padding:32px;line-height:1.6}}
h1{{font-family:Anton,Impact,sans-serif;letter-spacing:.5px;color:#E8722C;margin:0}}
h2{{color:#E8722C;font-size:1.1rem;margin:24px 0 6px}} h3{{margin:0 0 8px;font-size:.9rem;color:#E8722C}}
.meta{{opacity:.6;font-size:13px;margin:4px 0 22px}}
.tiles{{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px;margin-bottom:24px}}
.tile,.card{{background:#211a16;border:1px solid #3a2c24;border-radius:10px;padding:12px 14px}}
.lbl{{font-size:.68rem;text-transform:uppercase;letter-spacing:1px;opacity:.6}} .val{{font-size:1.1rem;font-weight:700}}
.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));gap:12px;margin:24px 0}}
table{{width:100%;border-collapse:collapse;font-size:13px}} td,th{{padding:4px 6px;border-bottom:1px solid #3a2c24;text-align:left}}
.pos{{color:#7fc8a9}} .neg{{color:#e0735e}} .critique{{font-size:15px}} strong{{color:#fff6e6}}
</style></head><body>
<h1>Trading Journal</h1>
<div class="meta">Last {days} days · {st['trades']} trades ({st['positions_opened']} entries) · MT5 history · generated {datetime.now():%Y-%m-%d %H:%M} · {html.escape(model)}</div>
<div class="tiles">{tiles_html}</div>
<div class="critique">{_md(text)}</div>
<div class="grid">{tables}</div>
<h2>Every trade</h2>
<div class="card"><table><tr><th>Opened (UTC)</th><th>Pair</th><th>Side</th><th>Entries</th><th>Lots</th><th>Avg in</th>
<th>Avg out</th><th>Stops</th><th>Risk %</th><th>Held</th><th>vs report</th><th>P/L</th></tr>{rows}</table></div>
</body></html>"""
    if return_doc:
        return doc
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out


def critique_history(h: dict, trades: list) -> tuple:
    from analyzer import generate
    from strategy_loader import load_strategy

    worst = sorted(trades, key=lambda t: t["pnl"])[:15]
    worst = [{k: (v.isoformat(timespec="minutes") if isinstance(v, datetime) else v) for k, v in t.items()}
             for t in worst]
    prompt = f"""You are this trader's coach, reviewing their ENTIRE MT5 history. Honest and specific, warm
but not soft. Plain language, short sentences. Every claim must cite a number from the data. Never invent
trades, numbers or patterns. Times are UTC. A "trade" groups scale-in entries on the same symbol and side.

READ THE MONEY CORRECTLY: the account was funded several times (account_now.deposits_in_period,
funding_events). Growth or shrinkage of the balance is NOT trading performance; use the "net" trading P/L.
"vs_report" only exists for recent trades (the daily report is new), so "no report" is most of history.

STOP DATA CAVEAT: MT5 history only records a stop set ON the entry order. Stops dragged on later are
invisible unless hit, so "no stop at entry" may overstate missing stops. Say so once.

SIZING CONTEXT FROM THE TRADER: neither "1% fixed risk" nor "full margin" fits their situation or
personality. Do not recommend either. They scale in with small lots and like to build a position.
Design a sizing model for THIS account and THIS style, using their real behaviour below
(stop distances they actually use, lot sizes, how losses grew when they added to losers).

DATA:
{json.dumps(h, indent=1, default=str)}

THEIR 15 WORST TRADES:
{json.dumps(worst, indent=1, default=str)}

Write markdown with exactly these sections:

## The Full Picture
All-time vs before-the-last-30-days vs last 30 days: trades, net P/L, win rate, avg win vs avg loss,
profit factor, worst loss as % of the account. Then one sentence on what the money actually did
(deposits vs trading result).

## Am I Improving?
Month by month: name the metrics that clearly improved recently and the ones that did not.
Be specific about what changed in behaviour (hold time, entries per trade, side, loss size, adding to
losers). Say whether 18 recent trades is enough to call it real, and what would confirm it.

## Never Again
The habits that cost the most across all history, biggest first, each with its all-time cost and
whether it is still happening in the last 30 days. Phrase each as a short "Don't ..." line first.

## Rule Adjustments
Concrete changes to THEIR written rules (quote or name the rule being changed), grouped under three
headings: **Execution** (entries, adds, exits), **Understanding** (reading bias/levels before acting,
using the daily report), **Patience** (waiting, hold time, cooling off). Every rule must be checkable
yes/no and tied to a number from the data.

## Sizing That Fits You
A sizing model that is neither 1% fixed nor full margin. Give actual numbers for the current balance:
a dollar risk budget per idea and how it is split across scale-in entries, max entries, where stops
go relative to the stops they really use, a daily loss limit and a stop-trading rule, and how the
budget grows (or shrinks) as the balance changes. Show the math in one or two lines. Explain why it
fits how they trade.

## Your Next 30 Days
3-5 lines: the scorecard to track weekly, with target numbers, so the next review can say yes or no.

THE TRADER'S STRATEGY RULES:
{load_strategy()}
"""
    text, backend, model_id, _, _ = generate(prompt, [], JOURNAL_MODEL, 6000)
    return text, f"{model_id} via {backend}"


def write_history_html(h: dict, trades: list, text: str, model: str) -> str:
    cur = h["account_now"]["currency"]

    def col(s, key, fmt="{}"):
        return fmt.format(s[key]) if s and s.get(key) is not None else "-"

    periods = [("All time", h["all_time"]), ("Before last 30d", h["before_last_30d"]), ("Last 30d", h["last_30d"])]
    metrics = [("Trades", "trades", "{}"), ("Entries", "positions_opened", "{}"), ("Net", "net", "{:+.2f}"),
               ("Win rate %", "win_rate_pct", "{}"), ("Avg win", "avg_win", "{:+.2f}"), ("Avg loss", "avg_loss", "{:+.2f}"),
               ("Profit factor", "profit_factor", "{}"), ("Entries per trade", "avg_entries_per_trade", "{}"),
               ("Added to losers", "added_to_losers", "{}"), ("Worst loss % acct", "biggest_loss_pct_of_account", "{}"),
               ("Max drawdown", "max_drawdown", "{:+.2f}"), ("Longest losing streak", "longest_losing_streak", "{}")]
    head = "".join(f"<th>{p}</th>" for p, _ in periods)
    body = "".join(f"<tr><td>{n}</td>" + "".join(f"<td>{col(s, k, f)}</td>" for _, s in periods) + "</tr>"
                   for n, k, f in metrics)
    comp = f"<div class='card'><h3>Overall vs recent</h3><table><tr><th></th>{head}</tr>{body}</table></div>"
    mcols = [("Trades", "trades"), ("Net", "net"), ("Win %", "win_rate_pct"), ("Entries/trade", "entries_per_trade"),
             ("Adds to losers", "added_to_losers"), ("Adds cost", "added_to_losers_cost"),
             ("Avg loss % acct", "avg_loss_pct_of_account"), ("Worst loss % acct", "worst_loss_pct_of_account"),
             ("<15 min %", "under_15min_share_pct"), ("Longs net", "longs_net"), ("Shorts net", "shorts_net")]

    def cell(r, k):
        v = r.get(k)
        cls = ("pos" if (v or 0) >= 0 else "neg") if k in ("net", "longs_net", "shorts_net") else ""
        return f"<td class='{cls}'>{'-' if v is None else v}</td>"

    mrows = "".join(f"<tr><td>{m}</td>" + "".join(cell(r, k) for _, k in mcols) + "</tr>"
                    for m, r in h["by_month"].items())
    mhead = "".join(f"<th>{n}</th>" for n, _ in mcols)
    month = f"<div class='card'><h3>Month by month</h3><table><tr><th>Month</th>{mhead}</tr>{mrows}</table></div>"
    a = h["account_now"]
    fund = (f"Deposits {a['deposits_in_period']:+.2f} {cur} · withdrawals {a['withdrawals_in_period']:+.2f} · "
            f"balance now {a['balance']:.2f}")
    os.makedirs(REPORTS_DIR, exist_ok=True)
    out = os.path.join(REPORTS_DIR, f"journal_history_{datetime.now():%Y%m%d_%H%M%S}.html")
    doc = write_html(h["all_time"], trades, text, model, 0, return_doc=True)
    doc = doc.replace("<title>Trading Journal - last 0 days</title>", "<title>Trading Journal - full history</title>")
    doc = doc.replace("<h1>Trading Journal</h1>", "<h1>Trading Journal · Full History</h1>")
    meta = (f'<div class="meta">Since {h["first_trade"]} · {h["all_time"]["trades"]} trades '
            f'({h["all_time"]["positions_opened"]} entries) · {fund} · generated {datetime.now():%Y-%m-%d %H:%M} · '
            f'{html.escape(model)}</div>')
    doc = re.sub(r'<div class="meta">.*?</div>', lambda _: meta, doc, count=1, flags=re.S)
    doc = doc.replace('<div class="critique">', comp + month + '<div class="critique">', 1)
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out


def run_history(open_browser: bool = True) -> str:
    data = fetch(3650)
    trades = group_trades(data["positions"])
    if not trades:
        raise SystemExit("No closed trades in the account history.")
    tag_vs_report(trades)
    h = history_stats(trades, data["positions"], data["account"])
    print(f"  {len(trades)} trades since {h['first_trade']}, net {h['all_time']['net']:+.2f}")
    text, model = critique_history(h, trades)
    out = write_history_html(h, trades, text, model)
    if open_browser:
        webbrowser.open(f"file:///{out.replace(os.sep, '/')}")
    return out


def run(days: int = 30, open_browser: bool = True) -> str:
    data = fetch(days)
    trades = group_trades(data["positions"])
    if not trades:
        raise SystemExit(f"No closed trades in the last {days} days.")
    tag_vs_report(trades)
    st = stats(trades, data["positions"], data["account"])
    print(f"  {st['trades']} trades from {st['positions_opened']} entries, net {st['net']:+.2f} "
          f"{st['account_now']['currency']}, win rate {st['win_rate_pct']}%")
    text, model = critique(st, trades, days)
    out = write_html(st, trades, text, model, days)
    if open_browser:
        webbrowser.open(f"file:///{out.replace(os.sep, '/')}")
    return out


if __name__ == "__main__":
    from analyzer import prompt_ai_mode
    prompt_ai_mode()
    if len(sys.argv) > 1 and sys.argv[1].lower() == "all":
        print(f"Saved: {run_history()}")
    else:
        d = int(sys.argv[1]) if len(sys.argv) > 1 and sys.argv[1].isdigit() else 30
        print(f"Saved: {run(d)}")
