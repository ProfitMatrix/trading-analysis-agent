"""
Your real account, open positions and recent trades, read from MT5.

The report used to know only its own previous plan, so it guessed at your fills
and sized trades for an account it assumed. This reads the truth from the broker:

  account   balance, equity, currency, leverage
  open      open positions per symbol: side, lots, entry, SL, TP, live P/L, R
  pending   working orders (limits/stops)
  closed    positions closed in the last 24h, grouped per symbol and side
  sizing    the IDEA BUDGET (strategy/03 section IX-X): budget per idea from Monday's
            balance, leg size, and the widest stop that fits 1 or 2 legs
  limits    today's losing ideas and P/L vs the daily limit, the week vs the weekly limit

Read-only: nothing here sends or changes an order.
"""
import math
from collections import defaultdict
from datetime import datetime, timedelta, timezone

from config import (GOLD_LEG_PER_BALANCE, IDEA_BUDGET_PCT, MT5_SYMBOL_MAP, NAS_FULL_BALANCE,
                    NAS_SMALL_PCT)

# 1-lot-minimum index CFDs (strategy section X): NAS100 and US30 share the small-account rule.
_NAS = {"NAS100", "US100", "USTEC", "US30", "DJ30", "WS30"}

_REVERSE = {v.upper(): k for k, v in MT5_SYMBOL_MAP.items()}


def _tv(broker_sym: str) -> str:
    return _REVERSE.get(broker_sym.upper(), broker_sym.upper())


def _broker(sym: str) -> str:
    return MT5_SYMBOL_MAP.get(sym.upper(), sym.upper())


def account_snapshot(symbols: list) -> dict:
    """Returns {} if MT5 isn't available; never raises."""
    try:
        import MetaTrader5 as mt5
        if not mt5.initialize():
            return {}
    except Exception:
        return {}

    acc = mt5.account_info()
    if acc is None:
        return {}
    wanted = {s.upper() for s in symbols}
    week = _week_state(acc.balance)
    mb = week["monday_balance"]
    budget = round(mb * IDEA_BUDGET_PCT / 100, 2)
    out = {
        "account": {"balance": acc.balance, "equity": acc.equity, "currency": acc.currency,
                    "leverage": acc.leverage, "server": acc.server,
                    "monday_balance": mb, "budget_pct": IDEA_BUDGET_PCT,
                    "idea_budget": budget, "half_budget": round(budget / 2, 2),
                    "daily_limit": round(2 * budget, 2), "weekly_limit": round(3 * budget, 2),
                    **week},
        "per_symbol": {},
    }
    a = out["account"]
    a["daily_limit_hit"] = a["today_losing_ideas"] >= 2 or a["today_net"] <= -a["daily_limit"]
    a["weekly_limit_hit"] = a["week_net"] <= -a["weekly_limit"]
    a["cooling_off_until"] = week.get("cooling_off_until")

    def slot(sym):
        return out["per_symbol"].setdefault(sym, {"open": [], "pending": [], "closed": [], "sizing": None})

    for sym in wanted:
        info = mt5.symbol_info(_broker(sym))
        if info and info.trade_tick_size:
            from mt5_data import usd_per_point
            per_point = usd_per_point(_broker(sym))  # $ per 1.0 price move per 1 lot (MT5 profit calculator)
            slot(sym)["sizing"] = _sizing(sym, per_point, info.volume_min, info.volume_step, mb, budget,
                                          info.spread * info.point)

    for p in mt5.positions_get() or []:
        sym = _tv(p.symbol)
        if sym not in wanted:
            continue
        side = "long" if p.type == 0 else "short"
        risk = abs(p.price_open - p.sl) if p.sl else None
        move = (p.price_current - p.price_open) * (1 if side == "long" else -1)
        slot(sym)["open"].append({
            "ticket": p.ticket, "side": side, "lots": p.volume, "entry": p.price_open,
            "sl": p.sl or None, "tp": p.tp or None, "price": p.price_current,
            "pnl": round(p.profit + p.swap, 2), "points": round(move, 2),
            "r": round(move / risk, 2) if risk else None,
        })

    for o in mt5.orders_get() or []:
        sym = _tv(o.symbol)
        if sym not in wanted:
            continue
        kinds = {2: "buy limit", 3: "sell limit", 4: "buy stop", 5: "sell stop"}
        slot(sym)["pending"].append({"ticket": o.ticket, "kind": kinds.get(o.type, str(o.type)),
                                     "lots": o.volume_current, "price": o.price_open,
                                     "sl": o.sl or None, "tp": o.tp or None})

    # Closed in the last 24h (deal times are broker server time; compare against the server clock).
    server_now = None
    for sym in wanted:
        t = mt5.symbol_info_tick(_broker(sym))
        if t and t.time:
            server_now = max(server_now or 0, t.time)
    if server_now:
        deals = mt5.history_deals_get(datetime.now() - timedelta(days=3), datetime.now() + timedelta(days=2)) or []
        by_pos = defaultdict(list)
        for d in deals:
            if d.time >= server_now - 86400 and d.symbol and _tv(d.symbol) in wanted:
                by_pos[d.position_id].append(d)
        groups = defaultdict(lambda: {"n": 0, "lots": 0.0, "entry_sum": 0.0, "exit_sum": 0.0, "pnl": 0.0})
        for deals_ in by_pos.values():
            opens = [d for d in deals_ if d.entry == 0]
            closes = [d for d in deals_ if d.entry in (1, 3)]
            if not opens or not closes:
                continue  # still open, or opened before the window
            side = "long" if opens[0].type == 0 else "short"
            g = groups[(_tv(opens[0].symbol), side)]
            g["n"] += 1
            g["lots"] += opens[0].volume
            g["entry_sum"] += opens[0].price
            g["exit_sum"] += sum(c.price for c in closes) / len(closes)
            g["pnl"] += sum(c.profit + c.commission + c.swap for c in deals_)
        for (sym, side), g in groups.items():
            slot(sym)["closed"].append({
                "side": side, "trades": g["n"], "lots": round(g["lots"], 2),
                "avg_entry": round(g["entry_sum"] / g["n"], 2), "avg_exit": round(g["exit_sum"] / g["n"], 2),
                "pnl": round(g["pnl"], 2),
            })
    return out


def _sizing(sym, per_point, min_lot, step, monday_balance, budget, spread) -> dict:
    """Idea-budget sizing for one pair: leg size, budget, and the widest stop for 1 or 2 legs."""
    nas = sym in _NAS
    if nas:
        small = monday_balance < NAS_FULL_BALANCE
        sym_budget = round(monday_balance * (NAS_SMALL_PCT if small else IDEA_BUDGET_PCT) / 100, 2)
        leg = min_lot if small else max(min_lot, math.floor(monday_balance / NAS_FULL_BALANCE) * min_lot)
        rule = (f"Index small-account rule (NAS100/US30): A+ only, 1 lot, budget {NAS_SMALL_PCT:g}% of Monday's "
                "balance; a losing index idea ends the day; only ONE index idea (NAS or US30) at a time"
                if small else "index normal idea budget; only ONE index idea (NAS or US30) at a time")
    else:
        sym_budget = budget
        legs_by_balance = math.floor(monday_balance / GOLD_LEG_PER_BALANCE) * min_lot
        leg = max(min_lot, round(legs_by_balance / step) * step) if step else min_lot
        rule = "1 leg only (balance under 200)" if monday_balance < 200 else "up to 2 zone legs, adds at breakeven"
    per_leg_pt = per_point * leg

    def sig(x):  # 4 significant figures, so forex stops (0.0103) and BTC stops (1031) both read right
        return float(f"{x:.4g}") if x else None

    return {
        "rule": rule, "leg_lots": round(leg, 2), "usd_per_point_per_leg": sig(per_leg_pt),
        "budget_A": sym_budget, "budget_B": round(sym_budget / 2, 2),
        "max_stop_pts_1_leg_A": sig(sym_budget / per_leg_pt) if per_leg_pt else None,
        "max_stop_pts_2_legs_A": sig(sym_budget / (2 * per_leg_pt)) if (per_leg_pt and not nas) else None,
        "max_stop_pts_1_leg_B": (None if (nas and monday_balance < NAS_FULL_BALANCE)
                                 else sig(sym_budget / 2 / per_leg_pt) if per_leg_pt else None),
        "spread_pts": float(f"{spread:.3g}") if spread else 0,
    }


def _week_state(balance_now: float) -> dict:
    """Monday's balance (excluding this week's deposits), this week's and today's results,
    and today's losing ideas, using the journal's idea grouping."""
    try:
        from journal import fetch, group_trades
        data = fetch(8)
    except Exception:
        return {"monday_balance": round(balance_now, 2), "week_net": 0.0, "today_net": 0.0,
                "today_ideas": 0, "today_losing_ideas": 0}
    now = datetime.now(timezone.utc)
    monday = (now - timedelta(days=now.weekday())).replace(hour=0, minute=0, second=0, microsecond=0)
    today = now.replace(hour=0, minute=0, second=0, microsecond=0)
    trades = group_trades(data["positions"])
    week_t = [t for t in trades if t["closed"] >= monday]
    today_t = [t for t in trades if t["closed"] >= today]
    week_net = round(sum(t["pnl"] for t in week_t), 2)
    deposits = sum(v for d, v in data["account"]["funding_events"] if d >= monday.date().isoformat())
    out = {"monday_balance": round(balance_now - week_net - deposits, 2), "week_net": week_net,
           "today_net": round(sum(t["pnl"] for t in today_t), 2), "today_ideas": len(today_t),
           "today_losing_ideas": sum(1 for t in today_t if t["pnl"] < 0)}
    losers = [t for t in today_t if t["pnl"] < 0]
    if losers:
        until = max(t["closed"] for t in losers) + timedelta(minutes=30)
        if until > now:
            out["cooling_off_until"] = until.strftime("%H:%M UTC")
    return out


def format_positions_block(snap: dict) -> str:
    if not snap:
        return ""
    a = snap["account"]
    cur = a["currency"]
    lines = [
        "YOUR ACCOUNT, SIZING AND POSITIONS (live from MT5, authoritative)",
        f"Balance {a['balance']:.2f} {cur}, equity {a['equity']:.2f}. Monday's balance {a['monday_balance']:.2f}.",
        f"IDEA BUDGET (strategy section IX): A+ = {a['idea_budget']:.2f} {cur} for the WHOLE idea (all legs), "
        f"B = {a['half_budget']:.2f}. Daily limit {a['daily_limit']:.2f} or 2 losing ideas; weekly limit "
        f"{a['weekly_limit']:.2f}.",
        f"Today: {a['today_ideas']} idea(s) closed, {a['today_losing_ideas']} losing, net {a['today_net']:+.2f}. "
        f"This week net {a['week_net']:+.2f}.",
    ]
    if a.get("daily_limit_hit"):
        lines.append("!! DAILY LIMIT HIT: every plan today must be WATCHLIST ONLY (no new trades until tomorrow).")
    if a.get("weekly_limit_hit"):
        lines.append("!! WEEKLY LIMIT HIT: watchlist only until next Monday.")
    if a.get("cooling_off_until"):
        lines.append(f"!! COOLING OFF after a losing idea: no new entries until {a['cooling_off_until']}.")
    lines += [
        "SIZING RULES FOR EVERY PLAN: give the grade's budget, the number of legs and lots, the stop distance in "
        "points, and the cash at risk for the whole idea (legs x lots x points x $/point). If the structural stop "
        "is wider than the max stop for 1 leg below, the plan is NO TRADE at that location: say so and name the "
        "tighter lower-timeframe trigger that would fit, never widen the budget. Adds only once open legs are at "
        "breakeven. Include the walk-away rule (section XI): runner + stop at breakeven + TP at the next HTF level.",
        "Open positions below are the trader's REAL fills: manage those ahead of the previous report's plan. "
        "A position with no SL gets flagged first.",
        "",
    ]
    for sym, s in snap["per_symbol"].items():
        lines.append(f"{sym}:")
        z = s.get("sizing")
        if z:
            two = (f", 2 legs <= {z['max_stop_pts_2_legs_A']} pts" if z.get("max_stop_pts_2_legs_A") else "")
            lines.append(f"  sizing: {z['rule']}. Leg = {z['leg_lots']} lots = {z['usd_per_point_per_leg']} {cur}/point. "
                         f"A+ budget {z['budget_A']} -> 1 leg stop <= {z['max_stop_pts_1_leg_A']} pts{two}. "
                         + (f"B budget {z['budget_B']} -> 1 leg stop <= {z['max_stop_pts_1_leg_B']} pts. "
                            if z.get("max_stop_pts_1_leg_B") else "B grade: NOT ALLOWED (A+ only). ")
                         + f"Spread ~{z['spread_pts']} pts (inside the stop).")
        for p in s["open"]:
            r = f", {p['r']:+.2f}R" if p["r"] is not None else ""
            lines.append(f"  OPEN {p['side']} {p['lots']} lots @ {p['entry']} | SL {p['sl'] or 'NONE'} | "
                         f"TP {p['tp'] or 'none'} | now {p['price']} ({p['points']:+} pts, {p['pnl']:+.2f}{r})")
        for o in s["pending"]:
            lines.append(f"  PENDING {o['kind']} {o['lots']} lots @ {o['price']} | SL {o['sl'] or 'NONE'} | TP {o['tp'] or 'none'}")
        for c in s["closed"]:
            lines.append(f"  CLOSED last 24h: {c['trades']} {c['side']} trade(s), {c['lots']} lots, avg entry "
                         f"{c['avg_entry']} -> avg exit {c['avg_exit']}, net {c['pnl']:+.2f}")
        if not (s["open"] or s["pending"] or s["closed"]):
            lines.append("  flat: no open, pending or recently closed trades")
    return "\n".join(lines)
