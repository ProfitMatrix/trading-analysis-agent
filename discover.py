"""
Strategy discovery engine.

This replaces the old "ask Claude to read backtest buckets" discovery path with
a deterministic, MT5-first validation pipeline:

1. Mine repeated behavior patterns around mature Grid Archive zones on the 15M chart.
2. Simulate next-bar entry, 2x ATR stop, next structural-zone target, 32-bar max hold.
3. Fail fast through OOS, 5-window walk-forward, permutation, and deflated-Sharpe gates.
4. Keep the older 286 three-condition scanner as supporting evidence only.
5. Save validated historical setups to discovered.json and produce a short briefing.

Important language: discovered setups are historical/statistical candidates, not
guarantees and not "winners."
"""
from __future__ import annotations

import itertools
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from conditions import CONDITIONS
from config import (
    BASE_DIR,
    DISCOVERY_SYMBOLS,
    DISCOVERY_CONTEXT_TFS,
    DISCOVERY_ENTRY_TF,
    DISCOVERY_CANDIDATE_CONDITIONS,
    DISCOVERY_MAX_HOLD_BARS,
    DISCOVERY_STOP_ATR_MULT,
    DISCOVERY_MIN_STRUCTURAL_RR,
    DISCOVERY_PRIMARY_RISK_PCT,
    DISCOVERY_ALTERNATE_RISK_PCT,
    DISCOVERY_MIN_TRADES,
    DISCOVERY_OOS_MIN_WINRATE,
    DISCOVERY_WALK_FORWARD_MIN_PASS,
    DISCOVERY_PERMUTATION_MAX_PVALUE,
    DISCOVERY_DEFLATED_SHARPE_MIN,
)
from structure import DetectConfig, atr, build_zones, detect_all, ema, find_swings, htf_bias_array


DISCOVERED_PATH = Path(BASE_DIR) / "discovered.json"
REJECTIONS_PATH = Path(BASE_DIR) / "logs" / "discovery_rejections.jsonl"
DECISIONS_PATH = Path(BASE_DIR) / "logs" / "briefing_decisions.jsonl"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _clean_symbols(symbols=None) -> list[str]:
    return [s.strip().upper() for s in (symbols or DISCOVERY_SYMBOLS) if s and s.strip()]


def _latest_bias_series(entry_index: pd.DatetimeIndex, htf: pd.DataFrame | None) -> np.ndarray:
    """Map latest closed HTF close-vs-EMA50 bias onto the 15M entry index."""
    out = np.full(len(entry_index), np.nan)
    if htf is None or htf.empty or "EMA_50" not in htf:
        return out
    right = pd.DataFrame({
        "t": pd.DatetimeIndex(htf.index).as_unit("ns"),
        "bias": np.sign(htf["Close"].to_numpy(float) - htf["EMA_50"].to_numpy(float)),
    }).dropna().sort_values("t")
    if right.empty:
        return out
    left = pd.DataFrame({"t": pd.DatetimeIndex(entry_index).as_unit("ns")})
    merged = pd.merge_asof(left, right, on="t", direction="backward")
    return merged["bias"].to_numpy()


def _context(entry_df: pd.DataFrame, data: dict) -> dict:
    return {
        "bias_4h": _latest_bias_series(entry_df.index, data.get("4h")),
        "bias_1d": _latest_bias_series(entry_df.index, data.get("1d")),
        "atr_median": entry_df["ATR"].rolling(50, min_periods=20).median().to_numpy()
        if "ATR" in entry_df else np.full(len(entry_df), np.nan),
    }


def _next_zone_target(entry: float, direction: str, zones: list[dict], min_risk: float):
    if direction == "long":
        cands = [z["lo"] for z in zones if z["lo"] > entry + min_risk]
        return min(cands) if cands else None
    cands = [z["hi"] for z in zones if z["hi"] < entry - min_risk]
    return max(cands) if cands else None


def _resolve(df: pd.DataFrame, i: int, direction: str, entry: float, stop: float,
             target: float, maxhold: int) -> dict:
    risk = abs(entry - stop)
    end = min(len(df) - 1, i + maxhold)
    exit_price = float(df["Close"].iloc[end])
    reason = "time"
    exit_i = end
    for j in range(i + 1, end + 1):
        h = float(df["High"].iloc[j])
        l = float(df["Low"].iloc[j])
        if direction == "long":
            hit_stop = l <= stop
            hit_target = h >= target
        else:
            hit_stop = h >= stop
            hit_target = l <= target
        if hit_stop and hit_target:
            exit_price, reason, exit_i = stop, "stop_ambiguous", j
            break
        if hit_stop:
            exit_price, reason, exit_i = stop, "stop", j
            break
        if hit_target:
            exit_price, reason, exit_i = target, "zone_target", j
            break
    r = (exit_price - entry) / risk if direction == "long" else (entry - exit_price) / risk
    return {"r": round(float(r), 3), "exit_i": exit_i, "exit_reason": reason, "exit_price": round(float(exit_price), 6)}


def _structural_events(symbol: str, df: pd.DataFrame, cfg: DetectConfig) -> list[dict]:
    swings = find_swings(df, cfg.swing_left, cfg.swing_right)
    atr_arr = atr(df, cfg.atr_period)
    ema_arr = ema(df, cfg.htf_ema)
    htf_arr = htf_bias_array(df, DISCOVERY_ENTRY_TF, cfg)
    events = []
    warmup = max(220, cfg.htf_ema, cfg.atr_period + cfg.swing_right)
    for i in range(warmup, len(df) - DISCOVERY_MAX_HOLD_BARS[DISCOVERY_ENTRY_TF] - 2):
        setup = detect_all(df, swings, atr_arr, i, cfg, ema_arr, htf_arr)
        if not setup:
            continue
        next_i = i + 1
        entry = float(df["Open"].iloc[next_i])
        a = float(atr_arr[i])
        if not np.isfinite(a) or a <= 0:
            continue
        direction = setup["dir"]
        stop = entry - DISCOVERY_STOP_ATR_MULT * a if direction == "long" else entry + DISCOVERY_STOP_ATR_MULT * a
        risk = abs(entry - stop)
        zones = build_zones(swings, i, a, cfg)
        target = _next_zone_target(entry, direction, zones, DISCOVERY_MIN_STRUCTURAL_RR * risk)
        if target is None:
            continue
        rr = abs(target - entry) / risk
        if rr < DISCOVERY_MIN_STRUCTURAL_RR:
            continue
        events.append({
            "symbol": symbol,
            "i": i,
            "entry_i": next_i,
            "timestamp": str(df.index[next_i]),
            "direction": direction,
            "setup": setup["setup"],
            "entry": round(entry, 6),
            "stop": round(float(stop), 6),
            "target": round(float(target), 6),
            "rr": round(float(rr), 3),
            "confluence": setup.get("confluence"),
            "confluence_refs": setup.get("confluence_refs", []),
        })
    return events


def _session_label(ts) -> str:
    try:
        t = pd.Timestamp(ts)
        if t.tzinfo is not None:
            t = t.tz_convert("US/Eastern")
        hour = t.hour + t.minute / 60.0
    except Exception:
        return "unknown"
    if 2 <= hour < 7:
        return "london_pre"
    if 7 <= hour < 9.5:
        return "ny_pre"
    if 9.5 <= hour < 12:
        return "ny_am"
    if 12 <= hour < 16:
        return "ny_pm"
    if hour >= 18 or hour < 2:
        return "asia"
    return "off"


def _pattern_record(symbol: str, df: pd.DataFrame, i: int, direction: str, pattern: str,
                    rule: str, zone: dict, atr_now: float, cfg: DetectConfig,
                    extra: dict | None = None) -> dict | None:
    """Build one trade candidate from a discovered price-behavior event."""
    next_i = i + 1
    if next_i >= len(df):
        return None
    entry = float(df["Open"].iloc[next_i])
    stop = entry - DISCOVERY_STOP_ATR_MULT * atr_now if direction == "long" else entry + DISCOVERY_STOP_ATR_MULT * atr_now
    risk = abs(entry - stop)
    swings = find_swings(df.iloc[:i + 1], cfg.swing_left, cfg.swing_right)
    zones = build_zones(swings, i, atr_now, cfg)
    target = _next_zone_target(entry, direction, zones, DISCOVERY_MIN_STRUCTURAL_RR * risk)
    if target is None:
        return None
    rr = abs(target - entry) / risk
    if rr < DISCOVERY_MIN_STRUCTURAL_RR:
        return None
    return {
        "symbol": symbol,
        "i": i,
        "entry_i": next_i,
        "timestamp": str(df.index[next_i]),
        "direction": direction,
        "setup": pattern,
        "pattern_name": pattern,
        "rule": rule,
        "entry": round(entry, 6),
        "stop": round(float(stop), 6),
        "target": round(float(target), 6),
        "rr": round(float(rr), 3),
        "zone": {
            "lo": round(float(zone["lo"]), 6),
            "hi": round(float(zone["hi"]), 6),
            "mid": round(float(zone["mid"]), 6),
            "touches": zone.get("touches"),
            "age": zone.get("age"),
            "score": zone.get("score"),
        },
        "session": _session_label(df.index[i]),
        "context": extra or {},
    }


def _mine_behavior_events(symbol: str, df: pd.DataFrame, cfg: DetectConfig) -> dict[str, list[dict]]:
    """Mine repeatable price behaviors around structural zones.

    This is the true pattern-finder layer. It does not start from indicator combos.
    It asks: what does price repeatedly do around mature zones, sweeps, failed
    breakouts, compression, and retests?
    """
    swings = find_swings(df, cfg.swing_left, cfg.swing_right)
    atr_arr = atr(df, cfg.atr_period)
    by_pattern: dict[str, list[dict]] = {
        "zone_sweep_reclaim": [],
        "failed_breakout_reentry": [],
        "compression_breakout": [],
        "retest_continuation": [],
        "first_touch_rejection": [],
    }
    warmup = max(220, cfg.atr_period + cfg.swing_right, 60)
    maxhold = DISCOVERY_MAX_HOLD_BARS[DISCOVERY_ENTRY_TF]
    close = df["Close"].to_numpy(float)
    open_ = df["Open"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)

    for i in range(warmup, len(df) - maxhold - 2):
        a = float(atr_arr[i]) if i < len(atr_arr) else float("nan")
        if not np.isfinite(a) or a <= 0:
            continue
        zones = build_zones(swings, i, a, cfg)
        if not zones:
            continue
        tol = 0.35 * a
        recent_range = float(np.mean(high[max(0, i - 8):i] - low[max(0, i - 8):i])) if i >= 8 else float("inf")
        prior_close = close[i - 1]

        for z in zones:
            # Mature zones are more meaningful, but do not overfit by requiring many touches.
            mature = z.get("touches", 0) >= 2 or z.get("age", 0) >= 30
            if not mature:
                continue

            # 1) Sweep and reclaim: liquidity poke through a zone, then close back through midpoint.
            if low[i] < z["lo"] - tol and close[i] > z["mid"]:
                ev = _pattern_record(symbol, df, i, "long", "zone_sweep_reclaim",
                                     "Sweep below demand zone, close back above midpoint, enter next bar.",
                                     z, a, cfg, {"sweep": "below_zone", "zone_priority": z.get("score")})
                if ev:
                    by_pattern["zone_sweep_reclaim"].append(ev)
            if high[i] > z["hi"] + tol and close[i] < z["mid"]:
                ev = _pattern_record(symbol, df, i, "short", "zone_sweep_reclaim",
                                     "Sweep above supply zone, close back below midpoint, enter next bar.",
                                     z, a, cfg, {"sweep": "above_zone", "zone_priority": z.get("score")})
                if ev:
                    by_pattern["zone_sweep_reclaim"].append(ev)

            # 2) Failed breakout re-entry: one candle leaves the zone, next candle rejects back inside.
            if prior_close < z["lo"] - tol and z["lo"] <= close[i] <= z["hi"] and close[i] > open_[i]:
                ev = _pattern_record(symbol, df, i, "long", "failed_breakout_reentry",
                                     "Prior close broke below zone; current candle re-entered bullish.",
                                     z, a, cfg, {"failure": "bear_break_failed"})
                if ev:
                    by_pattern["failed_breakout_reentry"].append(ev)
            if prior_close > z["hi"] + tol and z["lo"] <= close[i] <= z["hi"] and close[i] < open_[i]:
                ev = _pattern_record(symbol, df, i, "short", "failed_breakout_reentry",
                                     "Prior close broke above zone; current candle re-entered bearish.",
                                     z, a, cfg, {"failure": "bull_break_failed"})
                if ev:
                    by_pattern["failed_breakout_reentry"].append(ev)

            # 3) Compression breakout: volatility contracts near a zone, then candle closes beyond it.
            if recent_range < 0.75 * a and close[i] > z["hi"] + tol and close[i] > open_[i]:
                ev = _pattern_record(symbol, df, i, "long", "compression_breakout",
                                     "Eight-bar compression near zone, then bullish close above zone.",
                                     z, a, cfg, {"compression_range_atr": round(recent_range / a, 3)})
                if ev:
                    by_pattern["compression_breakout"].append(ev)
            if recent_range < 0.75 * a and close[i] < z["lo"] - tol and close[i] < open_[i]:
                ev = _pattern_record(symbol, df, i, "short", "compression_breakout",
                                     "Eight-bar compression near zone, then bearish close below zone.",
                                     z, a, cfg, {"compression_range_atr": round(recent_range / a, 3)})
                if ev:
                    by_pattern["compression_breakout"].append(ev)

            # 4) Retest continuation: prior breakout, retest into the zone, then close away.
            broke_up = np.any(close[max(0, i - 24):i] > z["hi"] + tol)
            broke_dn = np.any(close[max(0, i - 24):i] < z["lo"] - tol)
            if broke_up and low[i] <= z["hi"] + tol and close[i] > z["hi"] and close[i] > open_[i]:
                ev = _pattern_record(symbol, df, i, "long", "retest_continuation",
                                     "Prior bullish break; retest into zone; close back above zone.",
                                     z, a, cfg, {"retest": "support_after_breakout"})
                if ev:
                    by_pattern["retest_continuation"].append(ev)
            if broke_dn and high[i] >= z["lo"] - tol and close[i] < z["lo"] and close[i] < open_[i]:
                ev = _pattern_record(symbol, df, i, "short", "retest_continuation",
                                     "Prior bearish break; retest into zone; close back below zone.",
                                     z, a, cfg, {"retest": "resistance_after_breakdown"})
                if ev:
                    by_pattern["retest_continuation"].append(ev)

            # 5) First meaningful touch rejection: price tags a mature zone and rejects away.
            body = abs(close[i] - open_[i])
            lower_wick = min(open_[i], close[i]) - low[i]
            upper_wick = high[i] - max(open_[i], close[i])
            if (z["lo"] - tol) <= low[i] <= (z["hi"] + tol) and close[i] > z["hi"] and lower_wick > body:
                ev = _pattern_record(symbol, df, i, "long", "first_touch_rejection",
                                     "Tag mature demand zone, reject with lower wick, close above zone.",
                                     z, a, cfg, {"wick_to_body": round(lower_wick / max(body, 1e-9), 2)})
                if ev:
                    by_pattern["first_touch_rejection"].append(ev)
            if (z["lo"] - tol) <= high[i] <= (z["hi"] + tol) and close[i] < z["lo"] and upper_wick > body:
                ev = _pattern_record(symbol, df, i, "short", "first_touch_rejection",
                                     "Tag mature supply zone, reject with upper wick, close below zone.",
                                     z, a, cfg, {"wick_to_body": round(upper_wick / max(body, 1e-9), 2)})
                if ev:
                    by_pattern["first_touch_rejection"].append(ev)

    return by_pattern


def _validate_behavior_patterns(symbol: str, df: pd.DataFrame, pattern_events: dict[str, list[dict]]) -> tuple[list[dict], list[dict]]:
    validated, rejected = [], []
    candidate_count = sum(1 for events in pattern_events.values() if events)
    candidate_count = max(candidate_count, 1)
    for pattern, events in pattern_events.items():
        # Validate long/short separately. If both work, both can become candidates.
        for direction in ("long", "short"):
            raw = [e for e in events if e["direction"] == direction]
            trades = []
            for ev in raw:
                res = _resolve(df, ev["entry_i"], ev["direction"], ev["entry"], ev["stop"], ev["target"],
                               DISCOVERY_MAX_HOLD_BARS[DISCOVERY_ENTRY_TF])
                trades.append({**ev, **res})
            ok, stats, gate = _validate(symbol, (pattern, direction), trades, candidate_count)
            record = {
                "tag": "DISCOVERED",
                "candidate_type": "behavior_pattern",
                "symbol": symbol,
                "pattern_name": pattern,
                "direction": direction,
                "rule": raw[0]["rule"] if raw else "",
                "conditions": [pattern, direction],
                "entry_tf": DISCOVERY_ENTRY_TF,
                "context_tfs": DISCOVERY_CONTEXT_TFS,
                "structural_prerequisite": "mature Grid Archive zone behavior",
                "execution": {
                    "entry": "next bar open after behavior pattern confirms",
                    "stop": f"{DISCOVERY_STOP_ATR_MULT}x ATR",
                    "target": "next structural zone",
                    "min_structural_rr": DISCOVERY_MIN_STRUCTURAL_RR,
                    "max_hold_bars": DISCOVERY_MAX_HOLD_BARS[DISCOVERY_ENTRY_TF],
                },
                "stats": stats,
                "sample_trades": trades[-5:],
            }
            if ok:
                validated.append(record)
            else:
                rejected.append({"symbol": symbol, "pattern_name": pattern, "direction": direction,
                                 "killed_by_gate": gate, "stats": stats})
    return validated, rejected


def _trades_for_combo(df: pd.DataFrame, events: list[dict], combo: tuple, ctx: dict) -> list[dict]:
    trades = []
    for ev in events:
        i = ev["i"]
        if all(c.fn(df, i, ev["direction"], ctx) for c in combo):
            res = _resolve(
                df, ev["entry_i"], ev["direction"], ev["entry"], ev["stop"], ev["target"],
                DISCOVERY_MAX_HOLD_BARS[DISCOVERY_ENTRY_TF],
            )
            trades.append({**ev, **res})
    return trades


def _stats(trades: list[dict]) -> dict:
    rs = np.array([t["r"] for t in trades], dtype=float)
    wins = rs[rs > 0]
    losses = rs[rs <= 0]
    pf = float(wins.sum() / abs(losses.sum())) if losses.sum() != 0 else (float("inf") if len(wins) else 0.0)
    return {
        "n": int(len(rs)),
        "win_rate": round(float(np.mean(rs > 0)), 3) if len(rs) else 0.0,
        "expectancy_r": round(float(rs.mean()), 3) if len(rs) else 0.0,
        "profit_factor": round(pf, 3) if math.isfinite(pf) else "inf",
        "avg_r": round(float(rs.mean()), 3) if len(rs) else 0.0,
        "std_r": round(float(rs.std(ddof=1)), 3) if len(rs) > 1 else 0.0,
        "median_r": round(float(np.median(rs)), 3) if len(rs) else 0.0,
    }


def _walk_forward_pass(trades: list[dict]) -> dict:
    chunks = np.array_split(trades, 5)
    results = []
    for ch in chunks:
        if len(ch) < max(4, DISCOVERY_MIN_TRADES // 5):
            results.append(False)
            continue
        s = _stats(list(ch))
        results.append(s["expectancy_r"] > 0 and s["win_rate"] >= 0.50)
    rate = sum(results) / 5
    return {"passes": int(sum(results)), "windows": 5, "pass_rate": round(rate, 3), "ok": rate >= DISCOVERY_WALK_FORWARD_MIN_PASS}


def _permutation_pvalue(trades: list[dict], runs: int = 500) -> float:
    rs = np.array([t["r"] for t in trades], dtype=float)
    observed = rs.mean()
    centered = rs - observed
    rng = np.random.default_rng(7)
    better = 0
    for _ in range(runs):
        shuffled = rng.permutation(centered)
        if shuffled.mean() >= observed:
            better += 1
    return round((better + 1) / (runs + 1), 4)


def _deflated_sharpe(trades: list[dict], candidates: int) -> float:
    rs = np.array([t["r"] for t in trades], dtype=float)
    if len(rs) < 2 or rs.std(ddof=1) == 0:
        return 0.0
    sharpe = rs.mean() / rs.std(ddof=1) * math.sqrt(len(rs))
    penalty = math.sqrt(max(1.0, math.log(candidates)))
    return round(float(sharpe / penalty), 3)


def _validate(symbol: str, combo_names: tuple[str, ...], trades: list[dict], candidate_count: int) -> tuple[bool, dict, str]:
    base = _stats(trades)
    if base["n"] < DISCOVERY_MIN_TRADES:
        return False, base, "min_trades"
    ordered = sorted(trades, key=lambda t: t["timestamp"])
    split = int(len(ordered) * 0.70)
    oos = ordered[split:]
    oos_stats = _stats(oos)
    base["oos"] = oos_stats
    if oos_stats["n"] < max(5, DISCOVERY_MIN_TRADES // 4) or oos_stats["win_rate"] < DISCOVERY_OOS_MIN_WINRATE:
        return False, base, "oos"
    wf = _walk_forward_pass(ordered)
    base["walk_forward"] = wf
    if not wf["ok"]:
        return False, base, "walk_forward"
    p = _permutation_pvalue(ordered)
    base["permutation_pvalue"] = p
    if p > DISCOVERY_PERMUTATION_MAX_PVALUE:
        return False, base, "permutation"
    dsr = _deflated_sharpe(ordered, candidate_count)
    base["deflated_sharpe"] = dsr
    if dsr < DISCOVERY_DEFLATED_SHARPE_MIN:
        return False, base, "deflated_sharpe"
    return True, base, "validated"


def _rank_key(item: dict):
    s = item["stats"]
    return (
        s.get("expectancy_r", 0),
        s.get("oos", {}).get("win_rate", 0),
        s.get("profit_factor", 0) if isinstance(s.get("profit_factor"), (int, float)) else 99,
        s.get("n", 0),
    )


def _briefing(validated: list[dict], symbols: list[str]) -> dict:
    by_symbol = {}
    for sym in symbols:
        rows = [v for v in validated if v["symbol"] == sym]
        rows.sort(key=_rank_key, reverse=True)
        by_symbol[sym] = {
            "primary": rows[0] if rows else None,
            "alternate": rows[1] if len(rows) > 1 else None,
            "risk": {"primary_pct": DISCOVERY_PRIMARY_RISK_PCT, "alternate_pct": DISCOVERY_ALTERNATE_RISK_PCT},
            "status": "READY" if rows else "NO_TRADE",
        }
    all_rows = sorted(validated, key=_rank_key, reverse=True)
    return {
        "generated_at": _now(),
        "entry_timeframe": DISCOVERY_ENTRY_TF,
        "context_timeframes": DISCOVERY_CONTEXT_TFS,
        "per_symbol": by_symbol,
        "overall_best": all_rows[0] if all_rows else None,
        "summary": "Validated historical setups found." if all_rows else "NO TRADE: no setup passed all validation gates.",
    }


def run_strategy_discovery(symbols=None, persist: bool = True) -> dict:
    """Run MT5 strategy discovery and return/save discovered setups.

    Primary output is now behavior-pattern discovery: new repeatable price-action
    patterns mined around zones. The older 286 condition-combo scan is retained
    as supporting evidence only.
    """
    from mt5_data import get_market_data

    symbols = _clean_symbols(symbols)
    cfg = DetectConfig()
    combos = list(itertools.combinations(CONDITIONS, DISCOVERY_CANDIDATE_CONDITIONS))
    condition_candidate_count = len(combos)
    behavior_candidate_count = 0
    validated = []
    supporting_validated = []
    rejected = []
    coverage = {}

    for symbol in symbols:
        data = get_market_data(symbol)
        df = data.get(DISCOVERY_ENTRY_TF)
        if not isinstance(df, pd.DataFrame) or df.empty:
            coverage[symbol] = {"error": f"No {DISCOVERY_ENTRY_TF} MT5 data available."}
            continue

        # True discovery path: mine repeated price behaviors around mature zones.
        pattern_events = _mine_behavior_events(symbol, df, cfg)
        behavior_candidate_count += sum(1 for events in pattern_events.values() if events)
        behavior_validated, behavior_rejected = _validate_behavior_patterns(symbol, df, pattern_events)
        validated.extend(behavior_validated)
        rejected.extend(behavior_rejected)

        # Supporting path: existing 286 condition-combo scan after known structural events.
        ctx = _context(df, data)
        events = _structural_events(symbol, df, cfg)
        coverage[symbol] = {
            "bars": len(df),
            "behavior_events": {k: len(v) for k, v in pattern_events.items()},
            "behavior_candidates": sum(1 for events in pattern_events.values() if events),
            "structural_events": len(events),
            "source": data.get("current_price_source"),
        }
        for combo in combos:
            names = tuple(c.name for c in combo)
            trades = _trades_for_combo(df, events, combo, ctx)
            ok, stats, gate = _validate(symbol, names, trades, condition_candidate_count)
            record = {
                "tag": "DISCOVERED",
                "candidate_type": "confirmation_combo",
                "symbol": symbol,
                "conditions": list(names),
                "condition_descriptions": [c.description for c in combo],
                "entry_tf": DISCOVERY_ENTRY_TF,
                "context_tfs": DISCOVERY_CONTEXT_TFS,
                "structural_prerequisite": "valid Grid Archive structural setup/retest",
                "execution": {
                    "entry": "next bar open after 15M structural trigger and all confirmations",
                    "stop": f"{DISCOVERY_STOP_ATR_MULT}x ATR",
                    "target": "next structural zone",
                    "min_structural_rr": DISCOVERY_MIN_STRUCTURAL_RR,
                    "max_hold_bars": DISCOVERY_MAX_HOLD_BARS[DISCOVERY_ENTRY_TF],
                },
                "stats": stats,
                "sample_trades": trades[-5:],
            }
            if ok:
                supporting_validated.append(record)
            else:
                rejected.append({"symbol": symbol, "conditions": list(names), "killed_by_gate": gate, "stats": stats})

    validated.sort(key=_rank_key, reverse=True)
    supporting_validated.sort(key=_rank_key, reverse=True)
    total_candidate_count = behavior_candidate_count + condition_candidate_count * len(symbols)
    out = {
        "generated_at": _now(),
        "discovery_mode": "structure_event_pattern_mining",
        "candidate_count": total_candidate_count,
        "behavior_candidate_count": behavior_candidate_count,
        "condition_candidate_count": condition_candidate_count,
        "condition_count": len(CONDITIONS),
        "combo_size": DISCOVERY_CANDIDATE_CONDITIONS,
        "symbols": symbols,
        "coverage": coverage,
        "validation_thresholds": {
            "min_trades": DISCOVERY_MIN_TRADES,
            "oos_min_winrate": DISCOVERY_OOS_MIN_WINRATE,
            "walk_forward_min_pass": DISCOVERY_WALK_FORWARD_MIN_PASS,
            "permutation_max_pvalue": DISCOVERY_PERMUTATION_MAX_PVALUE,
            "deflated_sharpe_min": DISCOVERY_DEFLATED_SHARPE_MIN,
        },
        "validated": validated,
        "supporting_condition_combos": supporting_validated,
        "rejected_count": len(rejected),
        "briefing": _briefing(validated, symbols),
    }

    if persist:
        DISCOVERED_PATH.write_text(json.dumps(out, indent=2, default=str), encoding="utf-8")
        REJECTIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with REJECTIONS_PATH.open("a", encoding="utf-8") as f:
            for row in rejected:
                f.write(json.dumps({"run_at": out["generated_at"], **row}, default=str) + "\n")
        DECISIONS_PATH.parent.mkdir(parents=True, exist_ok=True)
        with DECISIONS_PATH.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"run_at": out["generated_at"], "briefing": out["briefing"]}, default=str) + "\n")
    return out


def load_discovered(path: str | os.PathLike = DISCOVERED_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text(encoding="utf-8"))


def discover_strategy(playbook: dict | None = None, focus: str = "", top_n: int = 25,
                      min_n: int = 20, symbols=None) -> dict:
    """Backward-compatible dashboard/backend entry point.

    The old signature accepted a playbook. The new product direction is MT5-first
    discovery, so playbook/focus/top_n/min_n are ignored except that `focus` can
    narrow symbols if it names XAUUSD or NAS100.
    """
    chosen = symbols
    if not chosen and focus and focus.strip().upper() in DISCOVERY_SYMBOLS:
        chosen = [focus.strip().upper()]
    result = run_strategy_discovery(chosen, persist=True)
    briefing = result["briefing"]
    return {
        "discovery": briefing["summary"],
        "briefing": briefing,
        "validated": result["validated"],
        "top_buckets": result["validated"][:top_n],
        "supporting_condition_combos": result.get("supporting_condition_combos", [])[:top_n],
        "n_considered": result["candidate_count"],
        "focus": focus or None,
        "model": "deterministic_mt5_discovery",
        "generated_at": result["generated_at"],
        "input_tokens": 0,
        "output_tokens": 0,
    }


if __name__ == "__main__":
    res = run_strategy_discovery()
    print(json.dumps({
        "generated_at": res["generated_at"],
        "candidate_count": res["candidate_count"],
        "validated": len(res["validated"]),
        "summary": res["briefing"]["summary"],
    }, indent=2))
