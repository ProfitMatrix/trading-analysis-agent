"""
Backtest experiments: trend filter x entry method (research only, not used live).

Runs the live setup detectors over deep MT5 history, then replays the same candidate
setups under each combination of

  trend filter   none | ema (current: next-TF-up 50 EMA) | mtf_any (composite trend
                 score agrees) | mtf (composite >= 25, i.e. labelled Bullish/Bearish)
                 | mtf_htf (1D and 4H both >= 25 in the trade direction)
  entry method   close (current: enter at the trigger close) | break (buy stop above
                 the trigger high / sell stop below the low, as the strategy docs say)
                 | limit50 (limit at 50% of the trigger candle) | wide (close entry,
                 stop 0.2 ATR further away)

so every variant is judged on one candidate pool. The trend score is the live
trend_bias.py formula, vectorised, using only bars that had closed at decision time.

The last LOCKBOX_MONTHS of data are never scored here; they are kept for one final
check of whichever variant wins.

Usage:
  python experiments.py                 # default watchlist, 1h/4h/1d
  python experiments.py XAUUSD EURUSD   # specific pairs
  python experiments.py --rebuild       # ignore cached candidates
"""
from __future__ import annotations

import bisect
import json
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

import structure as st
from backtester import (COST_OVERRIDE, MAXHOLD, _resolve, rolling_hurst, rolling_vol_regime,
                        session_info, spread_for)
from market_data import _add_indicators, _asset_class
from trend_bias import _TF_WEIGHTS, _HTF_AGREE, _MAX_RAW, _PIVOT_BARS, _SLOPE_BARS

CACHE_DIR      = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_cache")
HISTORY_BARS   = 60000            # 1H bars requested from MT5 (~8 years)
SERVER_TZ      = "Etc/GMT-2"      # MT5 server time, assumed UTC+2 (only affects session tags)
LOCKBOX_MONTHS = 6
PENDING_BARS   = 3                # bars a break/limit order stays live before it is cancelled
BREAK_BUF_ATR  = 0.05             # "a few pips" beyond the trigger high/low
WIDE_EXTRA_ATR = 0.20
TFS            = ("1h", "4h", "1d")
_TF_DUR        = {"1h": pd.Timedelta("1h"), "4h": pd.Timedelta("4h"),
                  "1d": pd.Timedelta("1D"), "1wk": pd.Timedelta("7D")}

TREND_VARIANTS = ("none", "ema", "mtf_any", "mtf", "mtf_htf")
ENTRY_VARIANTS = ("close", "break", "limit50", "wide")


# ── Data ─────────────────────────────────────────────────────────────────────

def load_history(symbol: str) -> dict:
    """{tf: OHLCV+indicators} for 1h/4h/1d/1wk, all resampled from one MT5 1H series,
    plus the round-trip cost (median recorded spread) in price units."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    path = os.path.join(CACHE_DIR, f"{symbol}_history.pkl")
    if os.path.exists(path) and time.time() - os.path.getmtime(path) < 86400:
        with open(path, "rb") as f:
            return pickle.load(f)

    import MetaTrader5 as mt5
    from mt5_data import _ensure_init, _mt5_symbol
    if not _ensure_init():
        raise RuntimeError(f"MT5 not reachable: {mt5.last_error()}")
    msym = _mt5_symbol(symbol)
    rates = mt5.copy_rates_from_pos(msym, mt5.TIMEFRAME_H1, 0, HISTORY_BARS)
    if rates is None or len(rates) == 0:
        raise RuntimeError(f"no MT5 history for {msym}: {mt5.last_error()}")
    raw = pd.DataFrame(rates)
    idx = pd.to_datetime(raw["time"], unit="s").dt.tz_localize(SERVER_TZ)
    h1 = (raw.set_index(idx)
             .rename(columns={"open": "Open", "high": "High", "low": "Low",
                              "close": "Close", "tick_volume": "Volume"})
          [["Open", "High", "Low", "Close", "Volume"]])
    info = mt5.symbol_info(msym)
    cost = float(np.median(raw["spread"])) * info.point if info else None

    agg = {"Open": "first", "High": "max", "Low": "min", "Close": "last", "Volume": "sum"}
    out = {"1h": h1}
    for tf, rule in (("4h", "4h"), ("1d", "1D"), ("1wk", "W")):
        out[tf] = h1.resample(rule).agg(agg).dropna()
    out = {tf: _add_indicators(df.copy()) for tf, df in out.items()}
    data = {"symbol": symbol, "asset_class": _asset_class(symbol), "cost": cost, **out}
    with open(path, "wb") as f:
        pickle.dump(data, f)
    return data


# ── Trend scores (live trend_bias formula, vectorised, no lookahead) ─────────

def _tf_scores(df: pd.DataFrame) -> np.ndarray:
    """trend_bias._score_tf for every bar: score using only bars <= that bar."""
    c, e9, e21, e50, e200 = (df[k].to_numpy(float) for k in ("Close", "EMA_9", "EMA_21", "EMA_50", "EMA_200"))
    atr, macd, rsi, adx = (df[k].to_numpy(float) for k in ("ATR", "MACD_hist", "RSI", "ADX"))
    hi, lo = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    n = len(df)

    with np.errstate(invalid="ignore"):
        raw = (np.where(c > e50, 2.0, -2.0) + np.where(c > e200, 2.0, -2.0)
               + np.where(e50 > e200, 1.5, -1.5))
        raw += np.where((c > e9) & (e9 > e21) & (e21 > e50) & (e50 > e200), 1.0,
                        np.where((c < e9) & (e9 < e21) & (e21 < e50) & (e50 < e200), -1.0, 0.0))
        prior50 = np.concatenate([np.full(_SLOPE_BARS, np.nan), e50[:-_SLOPE_BARS]])
        slope = (e50 - prior50) / atr
        raw += np.where(slope > 0.3, 1.5, np.where(slope < -0.3, -1.5, 0.0))
        raw += np.where(macd > 0, 1.0, np.where(macd < 0, -1.0, 0.0))
        raw += np.where(rsi > 55, 0.5, np.where(rsi < 45, -0.5, 0.0))

    # Swing structure: last two confirmed pivots (inside the live 150-bar window).
    p = _PIVOT_BARS
    highs, lows = [], []
    struct = np.zeros(n)
    for t in range(n):
        k = t - p
        if k >= p:
            if hi[k] == hi[k - p:k + p + 1].max():
                highs.append((k, hi[k]))
            if lo[k] == lo[k - p:k + p + 1].min():
                lows.append((k, lo[k]))
        if len(highs) >= 2 and len(lows) >= 2 and highs[-2][0] >= t - 149 + p and lows[-2][0] >= t - 149 + p:
            hh, hl = highs[-1][1] > highs[-2][1], lows[-1][1] > lows[-2][1]
            struct[t] = 2.0 if (hh and hl) else -2.0 if (not hh and not hl) else 0.0
    raw += struct

    raw = np.where(adx < 20, raw * 0.7, raw)
    score = np.clip(np.round(raw / _MAX_RAW * 100), -100, 100)
    bad = np.isnan(c) | np.isnan(e50) | np.isnan(e200)
    bad[:60] = True
    return np.where(bad, np.nan, score)


def trend_arrays(hist: dict, base_tf: str) -> dict:
    """Per base-TF bar: composite score, 1D and 4H scores, as of that bar's close."""
    base = hist[base_tf]
    decide = pd.DatetimeIndex(base.index + _TF_DUR[base_tf]).as_unit("ns")
    left = pd.DataFrame({"t": decide})
    per = {}
    for tf in _TF_WEIGHTS:
        df = hist.get(tf)
        if df is None or df.empty:
            continue
        right = pd.DataFrame({"t": pd.DatetimeIndex(df.index + _TF_DUR[tf]).as_unit("ns"),
                              "s": _tf_scores(df)}).dropna().sort_values("t")
        per[tf] = pd.merge_asof(left, right, on="t", direction="backward")["s"].to_numpy()

    num = np.zeros(len(base)); den = np.zeros(len(base))
    for tf, s in per.items():
        ok = ~np.isnan(s)
        num[ok] += s[ok] * _TF_WEIGHTS[tf]; den[ok] += _TF_WEIGHTS[tf]
    with np.errstate(invalid="ignore", divide="ignore"):
        comp = np.where(den > 0, np.round(num / den), np.nan)
    d1, h4 = per.get("1d"), per.get("4h")
    if d1 is not None and h4 is not None:
        with np.errstate(invalid="ignore"):
            agree = (d1 * h4 > 0) & (np.minimum(np.abs(d1), np.abs(h4)) >= 25)
            floor = agree & (np.abs(comp) < _HTF_AGREE)
        comp = np.where(floor, np.sign(d1) * _HTF_AGREE, comp)

    cfg = st.DetectConfig()
    ema_bias = st.htf_bias_array(base, base_tf, cfg)
    fallback = np.where(base["Close"].to_numpy() >= st.ema(base, cfg.htf_ema), 1.0, -1.0)
    fallback = np.where(np.isnan(st.ema(base, cfg.htf_ema)), np.nan, fallback)
    if ema_bias is None:
        ema_bias = fallback
    else:
        ema_bias = np.where(np.isnan(ema_bias.astype(float)), fallback, ema_bias)
    nan = np.full(len(base), np.nan)
    return {"comp": comp, "d1": d1 if d1 is not None else nan,
            "h4": h4 if h4 is not None else nan, "ema": ema_bias}


def trend_ok(variant: str, d: int, i: int, tr: dict) -> bool:
    if variant == "none":
        return True
    if variant == "ema":
        b = tr["ema"][i]
        return np.isnan(b) or b * d > 0
    comp = tr["comp"][i]
    if np.isnan(comp):
        return False
    if variant == "mtf_any":
        return comp * d > 0
    if variant == "mtf":
        return comp * d >= 25
    if variant == "mtf_htf":
        d1, h4 = tr["d1"][i], tr["h4"][i]
        return not (np.isnan(d1) or np.isnan(h4)) and d1 * d >= 25 and h4 * d >= 25
    raise ValueError(variant)


# ── Candidate setups (detected once, with the trend gate off) ────────────────

def candidates(symbol: str, tf: str, df: pd.DataFrame, rebuild: bool = False) -> dict:
    """{bar index: [setup, ...]}: every detector's setup at every bar, no trend gate."""
    path = os.path.join(CACHE_DIR, f"{symbol}_{tf}_cands.pkl")
    if not rebuild and os.path.exists(path) and os.path.getmtime(path) >= os.path.getmtime(
            os.path.join(CACHE_DIR, f"{symbol}_history.pkl")):
        with open(path, "rb") as f:
            return pickle.load(f)

    cfg = st.DetectConfig(htf_filter=False)
    swings = st.find_swings(df, cfg.swing_left, cfg.swing_right)
    swing_i = [s["i"] for s in swings]
    atr_arr = st.atr(df, cfg.atr_period)
    span = cfg.zone_lookback + cfg.swing_right + 10
    warmup = max(cfg.swing_right + 1, cfg.atr_period, cfg.htf_ema)
    out = {}
    for i in range(warmup, len(df) - 2):
        # Only swings near bar i: zones look back zone_lookback bars, the fib leg uses the
        # latest pivots, so the window gives the same answer as the full list, far faster.
        win = swings[bisect.bisect_left(swing_i, i - span):bisect.bisect_right(swing_i, i)]
        found = [s for fn in st._DETECTORS if (s := fn(df, win, atr_arr, i, cfg))]
        if found:
            out[i] = found
    with open(path, "wb") as f:
        pickle.dump(out, f)
    return out


# ── Entry methods and simulation ─────────────────────────────────────────────

def _fill(variant: str, s: dict, i: int, o, h, l, c, a: float):
    """(fill bar, entry, stop) or None if the order never fills / is invalidated first."""
    long = s["dir"] == "long"
    if variant == "close":
        return i, s["entry"], s["stop"]
    if variant == "wide":
        return i, s["entry"], s["stop"] - WIDE_EXTRA_ATR * a if long else s["stop"] + WIDE_EXTRA_ATR * a
    if variant == "break":
        level = h[i] + BREAK_BUF_ATR * a if long else l[i] - BREAK_BUF_ATR * a
    else:  # limit50
        level = (h[i] + l[i]) / 2
    for j in range(i + 1, min(len(c), i + 1 + PENDING_BARS)):
        if variant == "break":
            if (h[j] >= level) if long else (l[j] <= level):
                return j, (max(level, o[j]) if long else min(level, o[j])), s["stop"]
            if (l[j] <= s["stop"]) if long else (h[j] >= s["stop"]):
                return None                      # tail broken before entry: invalidated
        else:
            if (l[j] <= level) if long else (h[j] >= level):
                return j, (min(level, o[j]) if long else max(level, o[j])), s["stop"]
    return None


def simulate(symbol: str, tf: str, hist: dict, cands: dict, tr: dict, trend_v: str, entry_v: str,
             ctx: dict) -> list[dict]:
    df = hist[tf]
    o, h, l, c = st.ohlc_arrays(df)
    atr_arr = ctx["atr"]
    cfg = st.DetectConfig()
    maxhold = MAXHOLD.get(tf, 30)
    trades = []
    keys = sorted(cands)
    k = 0
    while k < len(keys):
        i = keys[k]
        ok = [s for s in cands[i] if trend_ok(trend_v, 1 if s["dir"] == "long" else -1, i, tr)]
        if not ok:
            k += 1
            continue
        s = max(ok, key=lambda x: x["confluence"])
        f = _fill(entry_v, s, i, o, h, l, c, atr_arr[i])
        if f is None:
            k += 1
            continue
        j, entry, stop = f
        long = s["dir"] == "long"
        risk = entry - stop if long else stop - entry
        if risk <= 0:
            k += 1
            continue
        tgt = s["zone_to_zone_target"]
        if tgt is not None and ((tgt <= entry) if long else (tgt >= entry)):
            tgt = None
        s2 = {**s, "pair": symbol, "tf": tf, "entry": entry, "stop": stop, "risk": risk,
              "zone_to_zone_target": tgt}
        # Spreads scale with price: ETH at $150 in 2018 did not cost today's $6 a trade.
        cost = ctx["cost"] * entry / ctx["last"]
        if j > i and ((l[j] <= stop) if long else (h[j] >= stop)):
            # Stop traded on the fill bar itself: count it as a full loss (conservative).
            cost_r = cost / risk
            _, _, sess = session_info(df.index[j], tf)
            t = {"pair": symbol, "tf": tf, "setup": s["setup"], "dir": s["dir"],
                 "entry_i": j, "exit_i": j, "entry_ts": str(df.index[j]), "exit_ts": str(df.index[j]),
                 "exit_reason": "stop_fillbar", "r_net": round(-1 - cost_r, 3),
                 "scaled_r": round(-1 - cost_r, 3), "mfe_r": 0.0, "mae_r": -1.0,
                 "confluence": s["confluence"], "session": sess}
        else:
            COST_OVERRIDE[symbol] = cost
            t = _resolve(df, j, s2, hist["asset_class"], cfg, maxhold, ctx["hurst"], ctx["vol"])
        t.update(trend_v=trend_v, entry_v=entry_v, signal_i=i, trend=tr["comp"][i])
        trades.append(t)
        k = bisect.bisect_right(keys, t["exit_i"])     # one position at a time
    return trades


# ── Scoring ──────────────────────────────────────────────────────────────────

def summarise(t: pd.DataFrame, cut: pd.Timestamp) -> dict:
    if t.empty:
        return {"n": 0}
    r = t["r_net"]
    wins, losses = r[r > 0].sum(), -r[r <= 0].sum()
    IS, OOS = t[t["ts"] < cut], t[t["ts"] >= cut]
    years = max((t["ts"].max() - t["ts"].min()).days / 365.25, 0.5)
    return {
        "n": len(t), "per_yr": round(len(t) / years, 1),
        "exp": round(r.mean(), 3), "t": round(r.mean() / (r.std(ddof=1) / np.sqrt(len(r))), 2) if len(r) > 2 else None,
        "scaled": round(t["scaled_r"].mean(), 3), "wr": round((r > 0).mean(), 3),
        "pf": round(wins / losses, 2) if losses else None,
        "dud": round((t["mfe_r"] < 0.5).mean(), 3),
        "is_exp": round(IS["r_net"].mean(), 3) if len(IS) else None,
        "oos_exp": round(OOS["r_net"].mean(), 3) if len(OOS) else None,
        "oos_n": len(OOS),
    }


def main(argv: list[str]):
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    rebuild = "--rebuild" in argv
    syms = [a.upper() for a in argv if not a.startswith("--")]
    if not syms:
        from config import DEFAULT_SYMBOLS
        syms = list(DEFAULT_SYMBOLS)

    all_trades = []
    for sym in syms:
        t0 = time.time()
        hist = load_history(sym)
        # MT5's recorded spread tends to understate real fills: price costs at the larger
        # of it and the backtester's assumption. _resolve reads COST_OVERRIDE.
        hist["cost"] = max(hist["cost"] or 0.0, spread_for(sym, hist["asset_class"]))
        COST_OVERRIDE[sym] = hist["cost"]
        print(f"[{sym}] {len(hist['1h'])} 1H bars {hist['1h'].index[0].date()} -> "
              f"{hist['1h'].index[-1].date()}, cost {hist['cost']:.6g}", flush=True)
        for tf in TFS:
            df = hist[tf]
            cands = candidates(sym, tf, df, rebuild)
            tr = trend_arrays(hist, tf)
            close = df["Close"].to_numpy(float)
            long_win = min(252, max(60, len(df) // 3))
            ctx = {"atr": st.atr(df, 14), "cost": hist["cost"], "last": float(close[-1]),
                   "hurst": rolling_hurst(close, window=min(120, long_win)),
                   "vol": rolling_vol_regime(close, short=20, long=long_win)}
            for tv in TREND_VARIANTS:
                for ev in ENTRY_VARIANTS:
                    all_trades += simulate(sym, tf, hist, cands, tr, tv, ev, ctx)
            print(f"   {tf}: {len(cands)} candidate bars  ({time.time() - t0:.0f}s)", flush=True)

    t = pd.DataFrame(all_trades)
    t["ts"] = pd.to_datetime(t["entry_ts"], utc=True)
    lockbox = t["ts"].max() - pd.DateOffset(months=LOCKBOX_MONTHS)
    dev = t[t["ts"] < lockbox]
    base = dev[(dev.trend_v == "ema") & (dev.entry_v == "close")]
    cut = base["ts"].quantile(0.7)

    rows = []
    for (tv, ev), g in dev.groupby(["trend_v", "entry_v"]):
        rows.append({"trend": tv, "entry": ev, **summarise(g, cut)})
    res = pd.DataFrame(rows).sort_values("exp", ascending=False)
    print(f"\nDev period {dev['ts'].min().date()} -> {lockbox.date()} "
          f"(in-sample < {cut.date()} <= out-of-sample). Lockbox after {lockbox.date()} untouched.")
    print(f"{len(res)} variants tried.\n")
    print(res.to_string(index=False))

    out = os.path.join(CACHE_DIR, "experiment_trades.pkl")
    t.to_pickle(out)
    with open(os.path.join(CACHE_DIR, "experiment_meta.json"), "w") as f:
        json.dump({"lockbox_start": str(lockbox), "is_oos_cut": str(cut), "symbols": syms}, f)
    print(f"\nTrades saved: {out}")


if __name__ == "__main__":
    main(sys.argv[1:])
