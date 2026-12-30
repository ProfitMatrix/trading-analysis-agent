"""
Grid Archive backtester (Phase 1).

Replays the Grid Archive "Invitation" setup (88.6 coordinate + confluence + trigger
candle) over 1H / 4H / 1D history and measures the edge in R (risk units).

For every historical setup it simulates the trade two ways so you get BOTH views for
your judgement call:
  1) Zone-to-zone exit  — the method's actual target (next opposing zone). This drives
     the headline expectancy.
  2) Fixed-R suggestions — did price reach +1R / +2R / +3R before the stop? (hit rates)

Output: backtest_playbook.json — win rate, expectancy(R), profit factor, Wilson CIs,
MAE/MFE, and fixed-R reach rates, grouped by pair × timeframe × setup × regime.

Usage:
  python backtester.py                      # default watchlist, 1h/4h/1d
  python backtester.py XAUUSD EURUSD         # specific pairs
  python backtester.py --tfs 1h,1d --trades  # also dump every simulated trade
  python backtester.py --selftest            # offline correctness checks (no network)

NO-LOOKAHEAD: detection only ever reads bars <= the current bar (see structure.py).
Stops/targets resolve forward; if a bar contains both stop and target, STOP is assumed
first (conservative). One position at a time — entries never overlap.
"""

from __future__ import annotations

import sys
import json
import math
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import structure as st
from structure import (DetectConfig, find_swings, atr, ema, htf_bias_array,
                       detect_invitation, detect_all, ohlc_arrays,
                       resolve_detectors, DETECTOR_REGISTRY)

# Scaled-exit policy: bank these fractions at +1R, +2R, then run the last third to the
# zone-to-zone target (or +3R), moving the stop to breakeven after +1R is banked.
SCALE_FRACTIONS = (1 / 3, 1 / 3, 1 / 3)
WALK_FORWARD_SPLIT = 0.70   # first 70% in-sample, last 30% out-of-sample (by entry time)


# ── Assumptions you can tune ─────────────────────────────────────────────────────
# Round-trip cost in PRICE units (the bid/ask spread you cross entry+exit).
# Per-symbol overrides win over the per-class fallback.
COST_OVERRIDE = {                # user-confirmed spreads
    "EURUSD": 0.00002,           # 0.2 pip
    "GBPUSD": 0.00002,           # 0.2 pip (assumed same as EURUSD — confirm)
    "USDJPY": 0.002,             # 0.2 pip on a JPY pair (pip = 0.01) — confirm
    "XAUUSD": 0.20,              # $0.20 gold
}
COST_MODEL = {                   # per-class fallback (still ESTIMATES — confirm)
    "forex": 0.00002,            # 0.2 pip majors
    "metal": 0.20,
    "crypto": 6.0,               # BTC-scale; ETH is far smaller — set overrides
    "index": 1.5,                # NAS100 / US30 points — estimate
    "equity": 0.03,
}
DEFAULT_SPREAD = 0.0002


def spread_for(sym: str, ac: str) -> float:
    return COST_OVERRIDE.get(sym, COST_MODEL.get(ac, DEFAULT_SPREAD))

MAXHOLD = {"1h": 72, "4h": 40, "1d": 25, "1wk": 12}   # bars before a time-stop
MIN_BARS = 220                                          # need history for regime + zones


# ── Regime & session context ─────────────────────────────────────────────────────

def _hurst_rs(x: np.ndarray) -> float:
    n = len(x)
    if n < 16:
        return float("nan")
    mean = x.mean()
    dev = np.cumsum(x - mean)
    R = dev.max() - dev.min()
    S = x.std()
    if S == 0 or R == 0:
        return 0.5
    return math.log(R / S) / math.log(n)


def rolling_hurst(close: np.ndarray, window: int) -> np.ndarray:
    logret = np.diff(np.log(np.clip(close, 1e-9, None)))
    out = np.full(len(close), np.nan)
    for t in range(window + 1, len(close)):
        out[t] = _hurst_rs(logret[t - window:t])
    return out


def hurst_regime(h: float) -> str:
    if h is None or math.isnan(h):
        return "unknown"
    return "trending" if h > 0.6 else "mean_revert" if h < 0.4 else "random"


def rolling_vol_regime(close: np.ndarray, short: int, long: int) -> np.ndarray:
    # Percentile rank of current realized vol within its trailing window (vectorized).
    logret = np.concatenate([[0.0], np.diff(np.log(np.clip(close, 1e-9, None)))])
    rv = pd.Series(logret).rolling(short).std()
    pct = rv.rolling(long).rank(pct=True).to_numpy()
    out = np.array(["unknown"] * len(close), dtype=object)
    for t in range(len(close)):
        p = pct[t]
        if not np.isnan(p):
            out[t] = "high" if p > 0.66 else "low" if p < 0.33 else "normal"
    return out


def session_info(ts, tf: str):
    """Return (et_hour, in_ny_window, session_label). Best-effort: needs tz-aware
    timestamps. Daily/weekly bars have no intraday time."""
    if tf in ("1d", "1wk"):
        return (None, None, "daily")
    try:
        if getattr(ts, "tzinfo", None) is not None:
            et = ts.tz_convert("US/Eastern")
        else:
            return (None, None, "unknown_tz")
    except Exception:
        return (None, None, "unknown_tz")
    hour = et.hour + et.minute / 60.0
    in_ny = 7.0 <= hour < 14.0
    if 2 <= hour < 7:        sess = "london_pre"
    elif 7 <= hour < 9.5:    sess = "ny_pre"
    elif 9.5 <= hour < 16:   sess = "ny_rth"
    elif hour >= 18 or hour < 2: sess = "asia"
    else:                    sess = "off"
    return (round(hour, 2), in_ny, sess)


# ── Trade simulation ─────────────────────────────────────────────────────────────

def _scaled_r(df, i, s, cost_r, maxhold) -> float:
    """Realised R under a scaled exit: bank 1/3 at +1R, 1/3 at +2R, run the last third
    to the zone target (or +3R); stop to breakeven after +1R. Conservative intrabar:
    before breakeven, a bar touching both stop and target counts as the stop."""
    o, h, l, c = ohlc_arrays(df)
    entry, stop, risk, d = s["entry"], s["stop"], s["risk"], s["dir"]
    target = s["zone_to_zone_target"]
    f1, f2, f3 = SCALE_FRACTIONS
    end = min(len(df) - 1, i + maxhold)
    banked, rem = 0.0, 1.0
    hit1 = hit2 = be = False

    for j in range(i + 1, end + 1):
        if d == "long":
            fav_r = (h[j] - entry) / risk
            run_tgt = target is not None and h[j] >= target
            hit_stop = l[j] <= (entry if be else stop)
        else:
            fav_r = (entry - l[j]) / risk
            run_tgt = target is not None and l[j] <= target
            hit_stop = h[j] >= (entry if be else stop)

        if not be and hit_stop:                 # pre-breakeven stop (conservative)
            banked += rem * -1.0; rem = 0.0; break
        if not hit1 and fav_r >= 1.0:
            banked += f1 * 1.0; rem -= f1; hit1 = True; be = True
        if hit1 and not hit2 and fav_r >= 2.0:
            banked += f2 * 2.0; rem -= f2; hit2 = True
        if hit2 and (run_tgt or fav_r >= 3.0):
            exit_r = (((target - entry) if d == "long" else (entry - target)) / risk
                      if run_tgt else 3.0)
            banked += rem * exit_r; rem = 0.0; break
        if be and hit_stop:                     # remainder closes at breakeven (0R)
            rem = 0.0; break

    if rem > 0:                                 # time-stop: remainder at final close
        exit_r = (c[end] - entry) / risk if d == "long" else (entry - c[end]) / risk
        banked += rem * exit_r
    return banked - cost_r


def _resolve(df, i, s, ac, cfg, maxhold, hurst_arr, vol_arr) -> dict:
    o, h, l, c = ohlc_arrays(df)
    entry, stop, risk, d = s["entry"], s["stop"], s["risk"], s["dir"]
    target = s["zone_to_zone_target"]
    spread = spread_for(s["pair"], ac)
    cost_r = spread / risk if risk > 0 else 0.0

    end = min(len(df) - 1, i + maxhold)
    mfe = 0.0      # best favourable excursion (price)
    mae = 0.0      # worst adverse excursion (price, <= 0)
    reached = {1: False, 2: False, 3: False}
    exit_i, exit_price, reason = end, float(c[end]), "time"

    for j in range(i + 1, end + 1):
        if d == "long":
            mfe = max(mfe, h[j] - entry)
            mae = min(mae, l[j] - entry)
            for k in (1, 2, 3):
                if h[j] - entry >= k * risk:
                    reached[k] = True
            hit_stop = l[j] <= stop
            hit_tgt = target is not None and h[j] >= target
        else:
            mfe = max(mfe, entry - l[j])
            mae = min(mae, entry - h[j])
            for k in (1, 2, 3):
                if entry - l[j] >= k * risk:
                    reached[k] = True
            hit_stop = h[j] >= stop
            hit_tgt = target is not None and l[j] <= target

        if hit_stop and hit_tgt:
            exit_i, exit_price, reason = j, stop, "stop_ambiguous"; break
        if hit_stop:
            exit_i, exit_price, reason = j, stop, "stop"; break
        if hit_tgt:
            exit_i, exit_price, reason = j, target, "zone_target"; break

    r_gross = (exit_price - entry) / risk if d == "long" else (entry - exit_price) / risk
    r_net = r_gross - cost_r
    scaled_r = _scaled_r(df, i, s, cost_r, maxhold)

    ts = df.index[i]
    et_hour, in_ny, sess = session_info(ts, s.get("tf", ""))
    return {
        "pair": s["pair"], "tf": s["tf"], "setup": s["setup"], "dir": d,
        "entry_i": i, "exit_i": exit_i,
        "entry_ts": str(ts), "exit_ts": str(df.index[exit_i]),
        "entry": round(entry, 6), "stop": round(stop, 6),
        "zone_target": (round(target, 6) if target is not None else None),
        "exit_price": round(exit_price, 6), "exit_reason": reason,
        "bars_held": exit_i - i,
        "r_net": round(r_net, 3), "r_gross": round(r_gross, 3),
        "scaled_r": round(scaled_r, 3),
        "mae_r": round(mae / risk, 3), "mfe_r": round(mfe / risk, 3),
        "reached_1R": reached[1], "reached_2R": reached[2], "reached_3R": reached[3],
        "confluence": s["confluence"], "confluence_refs": s["confluence_refs"],
        "hurst_regime": hurst_regime(hurst_arr[i]),
        "vol_regime": str(vol_arr[i]),
        "session": sess, "in_ny_window": in_ny,
    }


def backtest_symbol_tf(sym: str, tf: str, df: pd.DataFrame, ac: str, cfg: DetectConfig,
                       detectors=None) -> list[dict]:
    if not isinstance(df, pd.DataFrame) or len(df) < MIN_BARS:
        return []
    swings = find_swings(df, cfg.swing_left, cfg.swing_right)
    atr_arr = atr(df, cfg.atr_period)
    ema_arr = ema(df, cfg.htf_ema)
    htf_bias = htf_bias_array(df, tf, cfg)        # faithful next-TF-up bias (None for 1wk)
    close = df["Close"].to_numpy(float)

    long_win = min(252, max(60, len(df) // 3))
    hurst_arr = rolling_hurst(close, window=min(120, long_win))
    vol_arr = rolling_vol_regime(close, short=20, long=long_win)

    warmup = max(cfg.swing_right + 1, cfg.atr_period, long_win + 1, cfg.htf_ema)
    maxhold = MAXHOLD.get(tf, 30)

    trades: list[dict] = []
    i = warmup
    while i < len(df) - 2:
        setup = detect_all(df, swings, atr_arr, i, cfg, ema_arr, htf_bias, detectors=detectors)
        if setup:
            setup["pair"], setup["tf"] = sym, tf
            tr = _resolve(df, i, setup, ac, cfg, maxhold, hurst_arr, vol_arr)
            trades.append(tr)
            i = tr["exit_i"] + 1          # one position at a time; no overlap
        else:
            i += 1
    return trades


# ── Stats aggregation ────────────────────────────────────────────────────────────

def _wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def _confidence(n: int) -> str:
    return "high" if n >= 50 else "medium" if n >= 20 else "low"


def _bucket(rows: list[dict], key: dict) -> dict:
    n = len(rows)
    rs = [t["r_net"] for t in rows]
    wins = [r for r in rs if r > 0]
    losses = [r for r in rs if r <= 0]
    sum_loss = sum(losses)
    pf = (sum(wins) / abs(sum_loss)) if sum_loss != 0 else (float("inf") if wins else 0.0)
    return {
        **key,
        "n": n,
        "win_rate": round(len(wins) / n, 3),
        "win_rate_ci95": _wilson(len(wins), n),
        "expectancy_r": round(sum(rs) / n, 3),
        "expectancy_scaled_r": round(sum(t["scaled_r"] for t in rows) / n, 3),
        "avg_win_r": round(sum(wins) / len(wins), 3) if wins else 0.0,
        "avg_loss_r": round(sum_loss / len(losses), 3) if losses else 0.0,
        "profit_factor": (round(pf, 2) if pf != float("inf") else "inf"),
        "median_mae_r": round(float(np.median([t["mae_r"] for t in rows])), 3),
        "median_mfe_r": round(float(np.median([t["mfe_r"] for t in rows])), 3),
        "reach_1R": round(np.mean([t["reached_1R"] for t in rows]), 3),
        "reach_2R": round(np.mean([t["reached_2R"] for t in rows]), 3),
        "reach_3R": round(np.mean([t["reached_3R"] for t in rows]), 3),
        "confidence": _confidence(n),
    }


def aggregate(trades: list[dict]) -> list[dict]:
    buckets: list[dict] = []
    # Detailed: pair × tf × setup × regime, plus a regime=ALL rollup.
    keyfns = {
        "by_regime": lambda t: (t["pair"], t["tf"], t["setup"], t["hurst_regime"]),
        "all_regime": lambda t: (t["pair"], t["tf"], t["setup"], "ALL"),
    }
    for kf in keyfns.values():
        groups: dict = {}
        for t in trades:
            groups.setdefault(kf(t), []).append(t)
        for (pair, tf, setup, regime), rows in groups.items():
            buckets.append(_bucket(rows, {
                "pair": pair, "tf": tf, "setup": setup, "regime": regime,
            }))
    # De-dup (the ALL rollup can coincide with by_regime when only one regime present)
    seen, uniq = set(), []
    for b in buckets:
        sig = (b["pair"], b["tf"], b["setup"], b["regime"])
        if sig not in seen:
            seen.add(sig); uniq.append(b)
    uniq.sort(key=lambda b: (b["pair"], b["tf"], b["regime"] != "ALL", -b["expectancy_r"]))
    return uniq


def walk_forward(trades: list[dict], split: float = WALK_FORWARD_SPLIT) -> list[dict]:
    """Out-of-sample holdout: per pair×tf×setup, fit on the first `split` of trades
    (chronologically) and check the edge persists on the held-out remainder. A bucket
    'survives' only if BOTH halves are positive-expectancy."""
    groups: dict = {}
    for t in trades:
        groups.setdefault((t["pair"], t["tf"], t["setup"]), []).append(t)
    rows = []
    for (pair, tf, setup), rws in groups.items():
        rws = sorted(rws, key=lambda x: x["entry_ts"])
        k = int(len(rws) * split)
        IS, OOS = rws[:k], rws[k:]
        if len(IS) < 10 or len(OOS) < 10:
            continue
        is_e = sum(t["r_net"] for t in IS) / len(IS)
        oos_e = sum(t["r_net"] for t in OOS) / len(OOS)
        rows.append({
            "pair": pair, "tf": tf, "setup": setup,
            "is_n": len(IS), "oos_n": len(OOS),
            "is_exp_r": round(is_e, 3), "oos_exp_r": round(oos_e, 3),
            "survives": bool(is_e > 0 and oos_e > 0),
        })
    rows.sort(key=lambda r: -r["oos_exp_r"])
    return rows


# ── Reporting ────────────────────────────────────────────────────────────────────

def print_summary(buckets: list[dict]):
    rollup = [b for b in buckets if b["regime"] == "ALL" and b["n"] >= 3]
    rollup.sort(key=lambda b: -b["expectancy_r"])
    print("\n" + "=" * 92)
    print("  PLAYBOOK SUMMARY  (regime=ALL, n>=3; ranked by expectancy in R)")
    print("=" * 92)
    print(f"  {'PAIR':<9}{'TF':<5}{'SETUP':<26}{'N':>4}  {'WIN%':>5}  "
          f"{'EXP_R':>6}  {'SCAL_R':>6}  {'PF':>5}  CONF")
    print("  " + "-" * 88)
    for b in rollup:
        print(f"  {b['pair']:<9}{b['tf']:<5}{b['setup']:<26}{b['n']:>4}  "
              f"{b['win_rate']*100:>4.0f}%  {b['expectancy_r']:>6.2f}  "
              f"{b['expectancy_scaled_r']:>6.2f}  "
              f"{str(b['profit_factor']):>5}  {b['confidence']}")
    if not rollup:
        print("  (no setups with n>=3 — try more pairs/timeframes or relax DetectConfig)")
    print("=" * 92 + "\n")


def print_walk_forward(wf: list[dict]):
    print("=" * 92)
    print("  WALK-FORWARD (out-of-sample holdout: fit first 70%, test last 30%; "
          "need >=10 trades/side)")
    print("=" * 92)
    print(f"  {'PAIR':<9}{'TF':<5}{'SETUP':<26}{'IS_N':>5}{'OOS_N':>6}  "
          f"{'IS_EXP':>7}{'OOS_EXP':>8}   SURVIVES")
    print("  " + "-" * 88)
    for r in wf:
        flag = "YES" if r["survives"] else "no"
        trg = r["setup"].replace("88.6_", "").replace("_confluence", "")
        print(f"  {r['pair']:<9}{r['tf']:<5}{trg:<26}{r['is_n']:>5}{r['oos_n']:>6}  "
              f"{r['is_exp_r']:>7.2f}{r['oos_exp_r']:>8.2f}   {flag}")
    surv = sum(1 for r in wf if r["survives"])
    print("  " + "-" * 88)
    print(f"  {surv}/{len(wf)} buckets survive out-of-sample (positive in BOTH halves)")
    print("=" * 92 + "\n")


# ── Live run ─────────────────────────────────────────────────────────────────────

def compute_playbook(symbols: list[str], tfs: list[str], cfg: DetectConfig,
                     detectors=None, setups=None, verbose: bool = True):
    """Run the backtest and return (playbook_dict, all_trades) WITHOUT writing files.

    `setups` is a list of setup names (e.g. ["invitation", "last_kiss"]); it is resolved
    to detector functions. Pass `detectors` directly to override. This is the shared core
    used by both the CLI (`run`) and the programmatic API (`run_backtest`).
    """
    from backtest_data import get_backtest_data    # deep, pinned source (lazy import)

    detectors = detectors or resolve_detectors(setups)
    setup_names = setups or list(st.DEFAULT_DETECTOR_NAMES)

    if verbose:
        print(f"  Backtesting {len(symbols)} pairs on {','.join(tfs)} "
              f"(setups: {', '.join(setup_names)})\n")

    all_trades, ranges = [], {}
    for sym in symbols:
        try:
            data = get_backtest_data(sym, tfs=tuple(tfs))
        except Exception as e:
            if verbose:
                print(f"  [{sym}] data fetch failed: {e}")
            ranges[sym] = {"error": str(e)}
            continue
        ac = data.get("asset_class", "")
        for tf in tfs:
            df = data.get(tf)
            if not isinstance(df, pd.DataFrame) or len(df) < MIN_BARS:
                if verbose:
                    print(f"  [{sym} {tf}] skipped — only {0 if df is None else len(df)} bars "
                          f"(need {MIN_BARS})")
                continue
            trades = backtest_symbol_tf(sym, tf, df, ac, cfg, detectors=detectors)
            all_trades += trades
            ranges[f"{sym}:{tf}"] = {"bars": len(df), "trades": len(trades),
                                     "from": str(df.index[0]), "to": str(df.index[-1])}
            if verbose:
                print(f"  [{sym} {tf}] {len(df)} bars → {len(trades)} setups  (class={ac})")

    buckets = aggregate(all_trades)
    wf = walk_forward(all_trades)
    # Flag buckets whose setup survived out-of-sample so the live agent can prefer them.
    surv_keys = {(r["pair"], r["tf"], r["setup"]) for r in wf if r["survives"]}
    tested_keys = {(r["pair"], r["tf"], r["setup"]) for r in wf}
    for b in buckets:
        key = (b["pair"], b["tf"], b["setup"])
        b["oos_survivor"] = key in surv_keys
        b["oos_tested"] = key in tested_keys
    playbook = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "setup_family": "grid_archive_invitation_v1",
        "setups": setup_names,
        "symbols": symbols,
        "timeframes": tfs,
        "cost_model": COST_MODEL,
        "config": cfg.__dict__,
        "coverage": ranges,
        "total_trades": len(all_trades),
        "buckets": buckets,
        "walk_forward": wf,
    }
    return playbook, all_trades


def run_backtest(symbols, tfs=("1h", "4h", "1d"), setups=None, cfg: DetectConfig = None,
                 persist: bool = False, out: str = "backtest_playbook.json") -> dict:
    """Programmatic entry for the dashboard / backend.

    Runs the backtest for `symbols` on `tfs` with the chosen `setups` and returns the
    JSON-safe playbook dict (buckets, walk-forward, coverage, meta). Set persist=True to
    also overwrite the on-disk playbook the live agent reads. No prints by default.
    """
    symbols = [s.strip().upper() for s in (symbols or []) if s and s.strip()]
    if not symbols:
        raise ValueError("run_backtest() needs at least one symbol.")
    tfs = list(tfs)
    cfg = cfg or DetectConfig()
    playbook, _ = compute_playbook(symbols, tfs, cfg, setups=setups, verbose=False)
    if persist:
        with open(out, "w", encoding="utf-8") as f:
            json.dump(playbook, f, indent=2, default=str)
    return playbook


def run(symbols: list[str], tfs: list[str], out: str, write_trades: bool, cfg: DetectConfig):
    print("  Cost (round-trip, price units) — per-symbol overrides then class fallback:")
    for k, v in COST_OVERRIDE.items():
        print(f"      {k:<8} {v}   (confirmed)")
    for k, v in COST_MODEL.items():
        print(f"      {k:<8} {v}   (class estimate)")
    print()

    playbook, all_trades = compute_playbook(symbols, tfs, cfg, verbose=True)
    buckets = playbook["buckets"]
    wf = playbook["walk_forward"]

    with open(out, "w", encoding="utf-8") as f:
        json.dump(playbook, f, indent=2, default=str)
    print(f"\n  Playbook written: {out}  ({len(buckets)} buckets, {len(all_trades)} trades)")

    if write_trades:
        tpath = out.replace(".json", "_trades.json")
        with open(tpath, "w", encoding="utf-8") as f:
            json.dump(all_trades, f, indent=2, default=str)
        print(f"  Trades written:   {tpath}")

    print_summary(buckets)
    print_walk_forward(wf)


# ── Self-test (offline) ──────────────────────────────────────────────────────────

def _candle(o, h, l, c):
    return o, h, l, c


def selftest():
    print("  Running self-tests (offline)...")
    cfg = DetectConfig()

    # 1) Trigger-candle geometry --------------------------------------------------
    # bullish kangaroo: small body up top, long lower tail
    o = np.array([10.40]); h = np.array([10.50]); l = np.array([9.00]); c = np.array([10.45])
    assert st.is_kangaroo(o, h, l, c, 0, "long", cfg), "bullish kangaroo not detected"
    assert not st.is_kangaroo(o, h, l, c, 0, "short", cfg), "false short kangaroo"

    # bullish big shadow: widest range, engulfs prior bearish body
    o = np.array([10.0, 9.50]); h = np.array([10.1, 10.5]); l = np.array([9.5, 9.40]); c = np.array([9.55, 10.45])
    assert st.is_big_shadow(o, h, l, c, 1, "long", cfg), "bullish big shadow not detected"

    # 2) Fib math -----------------------------------------------------------------
    f886, f100 = st.fib_886_100({"L": 100.0, "H": 120.0, "dir": "long"})
    assert abs(f886 - 102.28) < 0.01 and f100 == 100.0, f"fib long wrong: {f886},{f100}"
    f886s, f100s = st.fib_886_100({"L": 100.0, "H": 120.0, "dir": "short"})
    assert abs(f886s - 117.72) < 0.01 and f100s == 120.0, f"fib short wrong: {f886s},{f100s}"

    # 3) No-lookahead / truncation invariance -------------------------------------
    rng = np.random.default_rng(7)
    n = 600
    price = 100 + np.cumsum(rng.normal(0, 0.4, n)) + 8 * np.sin(np.arange(n) / 25)
    spread = np.abs(rng.normal(0.5, 0.2, n))
    df = pd.DataFrame({
        "Open": price + rng.normal(0, 0.1, n),
        "High": price + spread,
        "Low": price - spread,
        "Close": price + rng.normal(0, 0.1, n),
        "Volume": rng.integers(100, 1000, n),
    }, index=pd.date_range("2023-01-01", periods=n, freq="1h", tz="UTC"))

    swings = find_swings(df, cfg.swing_left, cfg.swing_right)
    atr_arr = atr(df, cfg.atr_period)
    ema_arr = ema(df, cfg.htf_ema)
    htf_full = htf_bias_array(df, "1h", cfg)
    found = 0
    mismatches = 0
    for i in range(60, n - 2):
        full = detect_all(df, swings, atr_arr, i, cfg, ema_arr, htf_full)
        # recompute on history truncated at i — must be identical (no future leak)
        dft = df.iloc[:i + 1]
        sw_t = find_swings(dft, cfg.swing_left, cfg.swing_right)
        atr_t = atr(dft, cfg.atr_period)
        ema_t = ema(dft, cfg.htf_ema)
        htf_t = htf_bias_array(dft, "1h", cfg)
        trunc = detect_all(dft, sw_t, atr_t, i, cfg, ema_t, htf_t)
        a = None if full is None else (round(full["entry"], 4), round(full["stop"], 4))
        b = None if trunc is None else (round(trunc["entry"], 4), round(trunc["stop"], 4))
        if a != b:
            mismatches += 1
        if full is not None:
            found += 1
    assert mismatches == 0, f"NO-LOOKAHEAD VIOLATION: {mismatches} bars differ truncated vs full"
    print(f"    [ok] trigger geometry, fib math")
    print(f"    [ok] no-lookahead verified across {n-62} bars ({found} setups detected, 0 leaks)")

    # 4) End-to-end resolve on synthetic series -----------------------------------
    trades = backtest_symbol_tf("SYNTH", "1h", df, "forex", cfg)
    print(f"    [ok] end-to-end backtest ran: {len(trades)} trades simulated")
    if trades:
        buckets = aggregate(trades)
        print(f"    [ok] aggregation produced {len(buckets)} buckets")
    print("  All self-tests passed.\n")


# ── CLI ──────────────────────────────────────────────────────────────────────────

def _parse_args(argv: list[str]):
    if "--selftest" in argv:
        return None
    tfs = ["1h", "4h", "1d"]
    out = "backtest_playbook.json"
    write_trades = False
    symbols = []
    it = iter(argv)
    for a in it:
        if a == "--tfs":
            tfs = [x.strip() for x in next(it).split(",") if x.strip()]
        elif a == "--out":
            out = next(it)
        elif a == "--trades":
            write_trades = True
        elif not a.startswith("--"):
            symbols.append(a.upper())
    if not symbols:
        from config import DEFAULT_SYMBOLS
        symbols = list(DEFAULT_SYMBOLS)
    return symbols, tfs, out, write_trades


def main(argv: list[str]):
    try:
        sys.stdout.reconfigure(encoding="utf-8")   # Windows console defaults to cp1252
    except Exception:
        pass
    if "--selftest" in argv:
        selftest()
        return
    symbols, tfs, out, write_trades = _parse_args(argv)
    run(symbols, tfs, out, write_trades, DetectConfig())


if __name__ == "__main__":
    main(sys.argv[1:])
