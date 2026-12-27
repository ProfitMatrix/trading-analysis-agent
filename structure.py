"""
Grid Archive structural detection core (Phase 0).

Pure, POINT-IN-TIME price-action primitives. Every function reads only bars at or
before the "current" index — never the future — so the backtester (and the live
pipeline) can call them honestly. This is the foundation both Tier 1 (backtester)
and Tier 2 (live structural feed) build on.

Primitives, straight from the Grid Archive IP:
  - swing pivots (fractals)            → the structural skeleton
  - zones / "Beer Bellies"             → clustered pivots, scored by touches + age
  - order blocks (+ 50% midpoint)      → last opposite candle before displacement
  - 88.6% "Golden Coordinate" + 100%   → the entry coordinate and the invalidation
  - trigger candles                    → Kangaroo Tail (pin), Big Shadow (engulfing)
  - confluence score                   → does 88.6 align with a zone / OB midpoint?
  - detect_invitation()                → composite setup the backtester replays

No-lookahead contract: a swing at bar i is only "known" once it is confirmed
`right` bars later (confirm_i = i + right). Callers must filter on confirm_i <= now.
All other reads are bounded to indices <= now.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
import numpy as np
import pandas as pd


# ── Config ────────────────────────────────────────────────────────────────────

@dataclass
class DetectConfig:
    swing_left: int = 2          # fractal half-window (bars each side of a pivot)
    swing_right: int = 2
    atr_period: int = 14
    zone_tol_atr: float = 0.6    # how close (in ATR) a price must be to "touch" a level
    zone_cluster_atr: float = 0.8  # pivots within this ATR distance merge into one zone
    zone_lookback: int = 250     # bars of history considered for zones/OBs
    ob_disp_atr: float = 1.5     # candle range > this×ATR = displacement (impulse)
    ob_lookback: int = 150
    min_confluence: int = 60     # 0–100; below this the setup is not "an Invitation"
    kangaroo_wick: float = 0.5   # tail must be >= this fraction of the candle range
    kangaroo_body: float = 0.34  # body must be <= this fraction of the range
    engulf_widest_n: int = 10    # Big Shadow must be widest range of last N candles
    stop_buf_atr: float = 0.10   # structural stop buffer beyond the invalidation wick
    target_r_multiples: tuple = (1.0, 2.0, 3.0)  # fixed-R suggestions recorded alongside zone-to-zone
    htf_filter: bool = True      # "higher-timeframe bias governs": only trade with the trend
    htf_ema: int = 200           # same-series EMA fallback when no HTF series is available
    htf_bias_ema: int = 50       # EMA period on the NEXT-timeframe-up series (faithful bias)
    last_kiss_lookback: int = 40  # bars to look back for the breakout that precedes a retest
    # NOTE: the two filters below were tested at (2, 0.8) to "refine" Last Kiss. Walk-forward
    # showed it BACKFIRED — over-filtered and removed the strong BTCUSD/GBPUSD last_kiss
    # survivors (5 -> 2). Reverted to no-op defaults; kept configurable for future study.
    last_kiss_min_touches: int = 1        # 1 = no filter (was 2)
    last_kiss_min_range_atr: float = 0.0  # 0 = no filter (was 0.8)


# ── Low-level helpers ───────────────────────────────────────────────────────────

def ohlc_arrays(df: pd.DataFrame):
    return (df["Open"].to_numpy(dtype=float),
            df["High"].to_numpy(dtype=float),
            df["Low"].to_numpy(dtype=float),
            df["Close"].to_numpy(dtype=float))


def atr(df: pd.DataFrame, period: int = 14) -> np.ndarray:
    """Wilder ATR as a numpy array aligned to df (NaN until `period` bars exist)."""
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    c = df["Close"].to_numpy(float)
    prev_c = np.concatenate([[c[0]], c[:-1]])
    tr = np.maximum(h - l, np.maximum(np.abs(h - prev_c), np.abs(l - prev_c)))
    out = np.full(len(tr), np.nan)
    if len(tr) >= period:
        out[period - 1] = tr[:period].mean()
        for i in range(period, len(tr)):
            out[i] = (out[i - 1] * (period - 1) + tr[i]) / period
    return out


def ema(df: pd.DataFrame, period: int) -> np.ndarray:
    """EMA of close as a numpy array (uses only past/current bars → no lookahead)."""
    return df["Close"].ewm(span=period, adjust=False, min_periods=period).mean().to_numpy()


_NEXT_TF = {"1h": "4h", "4h": "1d", "1d": "1wk"}
_RESAMPLE = {"4h": "4h", "1d": "1D", "1wk": "1W"}
_DURATION = {"4h": pd.Timedelta("4h"), "1d": pd.Timedelta("1D"), "1wk": pd.Timedelta("7D")}


def htf_bias_array(df: pd.DataFrame, tf: str, cfg: DetectConfig) -> np.ndarray | None:
    """Faithful 'higher-timeframe bias governs': resample to the next TF up, take the
    sign of close-vs-EMA there, and map each base bar to the last HTF bar that had
    FULLY CLOSED by that bar's time (merge_asof on HTF end-times → no lookahead).

    Returns an array (+1 bull / -1 bear / nan) aligned to df, or None if the next TF
    up isn't defined (e.g. weekly) or there isn't enough HTF history."""
    nxt = _NEXT_TF.get(tf)
    if not nxt or not isinstance(df.index, pd.DatetimeIndex):
        return None
    h = (df.resample(_RESAMPLE[nxt])
         .agg({"Open": "first", "High": "max", "Low": "min",
               "Close": "last", "Volume": "sum"})
         .dropna())
    if len(h) < cfg.htf_bias_ema:        # need >=1 valid EMA point; threshold must match
        return None                       # truncated vs full exactly (no-lookahead boundary)
    he = h["Close"].ewm(span=cfg.htf_bias_ema, adjust=False,
                        min_periods=cfg.htf_bias_ema).mean()
    bias = np.sign(h["Close"] - he)
    end = h.index + _DURATION[nxt]            # an HTF bar is usable only after it ends
    # yfinance/resample can yield mixed datetime resolutions ([s] vs [us]); unify to ns
    # so merge_asof's key dtypes match.
    left_t = pd.DatetimeIndex(df.index).as_unit("ns")
    end = pd.DatetimeIndex(end).as_unit("ns")
    right = (pd.DataFrame({"t": end, "bias": bias.to_numpy()})
             .dropna().sort_values("t"))
    merged = pd.merge_asof(pd.DataFrame({"t": left_t}), right,
                           on="t", direction="backward")
    return merged["bias"].to_numpy()


def find_swings(df: pd.DataFrame, left: int = 2, right: int = 2) -> list[dict]:
    """Fractal swing highs/lows. Each pivot carries confirm_i = i + right; it must
    not be used by any decision made before bar confirm_i."""
    h = df["High"].to_numpy(float)
    l = df["Low"].to_numpy(float)
    n = len(df)
    swings: list[dict] = []
    for i in range(left, n - right):
        wh = h[i - left:i + right + 1]
        wl = l[i - left:i + right + 1]
        if h[i] >= wh.max() and int(np.argmax(wh)) == left:
            swings.append({"i": i, "price": float(h[i]), "kind": "H", "confirm_i": i + right})
        if l[i] <= wl.min() and int(np.argmin(wl)) == left:
            swings.append({"i": i, "price": float(l[i]), "kind": "L", "confirm_i": i + right})
    return swings


# ── Zones ("Beer Bellies") ──────────────────────────────────────────────────────

def build_zones(swings: list[dict], now_i: int, atr_now: float, cfg: DetectConfig) -> list[dict]:
    """Cluster confirmed pivots (within zone_lookback of now_i) into price bands.
    Each zone is scored by touch count and age — 'zones get better with age.'"""
    if not atr_now or math.isnan(atr_now):
        return []
    pts = [s for s in swings
           if s["confirm_i"] <= now_i and s["i"] >= now_i - cfg.zone_lookback]
    if not pts:
        return []
    tol = atr_now * cfg.zone_cluster_atr
    pts.sort(key=lambda s: s["price"])

    zones: list[dict] = []
    cur = [pts[0]]
    for s in pts[1:]:
        if s["price"] - cur[-1]["price"] <= tol:
            cur.append(s)
        else:
            zones.append(_finalize_zone(cur, now_i))
            cur = [s]
    zones.append(_finalize_zone(cur, now_i))
    return zones


def _finalize_zone(members: list[dict], now_i: int) -> dict:
    prices = [m["price"] for m in members]
    lo, hi = min(prices), max(prices)
    last_i = max(m["i"] for m in members)
    age = now_i - last_i
    touches = len(members)
    # Score: more touches and older (matured) zones rank higher; fresh single touches low.
    score = min(100, touches * 25 + min(age, 200) // 10)
    return {"lo": lo, "hi": hi, "mid": (lo + hi) / 2.0,
            "touches": touches, "last_i": last_i, "age": age, "score": score}


# ── Order blocks ─────────────────────────────────────────────────────────────────

def find_order_blocks(df: pd.DataFrame, atr_arr: np.ndarray, now_i: int, cfg: DetectConfig) -> list[dict]:
    """Last opposite-colour candle before a displacement move. Box drawn wick-to-wick;
    midpoint is the 50% equilibrium. Marked mitigated once price revisits the midpoint."""
    o, h, l, c = ohlc_arrays(df)
    start = max(1, now_i - cfg.ob_lookback)
    obs: list[dict] = []
    for i in range(start, now_i + 1):
        a = atr_arr[i]
        if a is None or math.isnan(a) or a <= 0:
            continue
        if (h[i] - l[i]) <= cfg.ob_disp_atr * a:
            continue
        if c[i] > o[i]:                       # bullish displacement → bullish OB (demand)
            j = i - 1
            while j >= start and c[j] >= o[j]:
                j -= 1
            direction = "bull"
        elif c[i] < o[i]:                     # bearish displacement → bearish OB (supply)
            j = i - 1
            while j >= start and c[j] <= o[j]:
                j -= 1
            direction = "bear"
        else:
            continue
        if j < start:
            continue
        mid = (h[j] + l[j]) / 2.0
        # Mitigation: did price trade through the midpoint after formation (bars j+1..now)?
        seg_lo = l[j + 1:now_i + 1]
        seg_hi = h[j + 1:now_i + 1]
        mitigated = bool(len(seg_lo) and (seg_lo.min() <= mid <= seg_hi.max()))
        obs.append({"lo": float(l[j]), "hi": float(h[j]), "mid": float(mid),
                    "dir": direction, "i": j, "mitigated": mitigated})
    return obs


# ── Fibonacci coordinate ──────────────────────────────────────────────────────────

def latest_leg(swings: list[dict], now_i: int) -> dict | None:
    """Most recent confirmed swing leg (alternating L→H or H→L) as of now_i."""
    conf = [s for s in swings if s["confirm_i"] <= now_i]
    if len(conf) < 2:
        return None
    conf.sort(key=lambda s: s["i"])
    last = conf[-1]
    prev = next((s for s in reversed(conf[:-1]) if s["kind"] != last["kind"]), None)
    if prev is None:
        return None
    if last["kind"] == "H":                # up leg: prev Low → last High → long retracement
        return {"L": prev["price"], "H": last["price"], "dir": "long",
                "low_i": prev["i"], "high_i": last["i"]}
    return {"H": prev["price"], "L": last["price"], "dir": "short",   # down leg → short
            "high_i": prev["i"], "low_i": last["i"]}


def fib_886_100(leg: dict) -> tuple[float, float]:
    """Return (88.6% deep-discount coordinate, 100% invalidation) for the leg."""
    L, H = leg["L"], leg["H"]
    rng = H - L
    if leg["dir"] == "long":               # retrace down from H toward L
        return H - 0.886 * rng, L           # 88.6 near the low; 100% = swing origin (L)
    return L + 0.886 * rng, H               # short: retrace up; 100% = H


# ── Trigger candles ("Bible" patterns) ──────────────────────────────────────────

def is_kangaroo(o, h, l, c, i, direction: str, cfg: DetectConfig) -> bool:
    rng = h[i] - l[i]
    if rng <= 0:
        return False
    body = abs(c[i] - o[i])
    lower_wick = min(o[i], c[i]) - l[i]
    upper_wick = h[i] - max(o[i], c[i])
    if body > cfg.kangaroo_body * rng:
        return False
    if direction == "long":                # long lower tail, body in top third
        return lower_wick >= cfg.kangaroo_wick * rng and upper_wick <= 0.25 * rng
    return upper_wick >= cfg.kangaroo_wick * rng and lower_wick <= 0.25 * rng


def is_big_shadow(o, h, l, c, i, direction: str, cfg: DetectConfig) -> bool:
    if i < 1:
        return False
    rng = h[i] - l[i]
    n0 = max(0, i - cfg.engulf_widest_n + 1)
    widest = rng >= (h[n0:i + 1] - l[n0:i + 1]).max() - 1e-9
    if not widest:
        return False
    prev_lo, prev_hi = min(o[i - 1], c[i - 1]), max(o[i - 1], c[i - 1])
    if direction == "long":                # bullish engulf of prior body
        return c[i] > o[i] and o[i] <= prev_lo and c[i] >= prev_hi
    return c[i] < o[i] and o[i] >= prev_hi and c[i] <= prev_lo


def detect_trigger(df, i, direction: str, cfg: DetectConfig) -> str | None:
    o, h, l, c = ohlc_arrays(df)
    if is_kangaroo(o, h, l, c, i, direction, cfg):
        return "kangaroo"
    if is_big_shadow(o, h, l, c, i, direction, cfg):
        return "big_shadow"
    return None


# ── Confluence ────────────────────────────────────────────────────────────────────

def confluence_at(level: float, direction: str, zones: list[dict], obs: list[dict],
                  atr_now: float, cfg: DetectConfig) -> dict:
    """Does the 88.6 coordinate align with a structural zone or an unmitigated OB
    midpoint? Returns a 0–100 score and the aligned references."""
    tol = atr_now * cfg.zone_tol_atr
    score = 40                              # 88.6 coordinate present
    refs: list[str] = []

    zone_hit = next((z for z in zones if (z["lo"] - tol) <= level <= (z["hi"] + tol)), None)
    if zone_hit:
        score += min(30, 10 + zone_hit["score"] // 5)
        refs.append(f"zone[{zone_hit['lo']:.4g}-{zone_hit['hi']:.4g}]×{zone_hit['touches']}")

    want = "bull" if direction == "long" else "bear"
    ob_hit = next((ob for ob in obs
                   if ob["dir"] == want and not ob["mitigated"]
                   and abs(ob["mid"] - level) <= tol), None)
    if ob_hit:
        score += 30
        refs.append(f"OB_mid[{ob_hit['mid']:.4g}]")

    return {"score": min(100, score), "refs": refs,
            "zone": zone_hit, "ob": ob_hit}


# ── Composite: the Invitation ───────────────────────────────────────────────────

def detect_invitation(df: pd.DataFrame, swings: list[dict], atr_arr: np.ndarray,
                      i: int, cfg: DetectConfig, ema_arr: np.ndarray = None,
                      htf_bias_arr: np.ndarray = None) -> dict | None:
    """At bar i (using only bars <= i), is a Grid Archive 'Invitation' valid?

    Sequence: price taps the 88.6 coordinate of the latest leg, that coordinate has
    confluence with a zone/OB midpoint, and a directional trigger candle CLOSES at i.
    Entry = trigger close; stop = beyond the structural wick / 100% invalidation.

    HTF-bias filter (cfg.htf_filter): when ema_arr is supplied, a long only fires with
    close above the trend EMA and a short only below it — "higher-timeframe bias governs."
    """
    a = atr_arr[i]
    if a is None or math.isnan(a) or a <= 0:
        return None
    leg = latest_leg(swings, i)
    if leg is None:
        return None

    o, h, l, c = ohlc_arrays(df)
    f886, f100 = fib_886_100(leg)
    tol = a * cfg.zone_tol_atr
    direction = leg["dir"]

    # Higher-timeframe bias gate. Prefer the faithful next-TF-up bias; fall back to the
    # same-series EMA proxy. Skipped only when neither is available / still warming up.
    if cfg.htf_filter:
        bias = None
        if htf_bias_arr is not None:
            hb = htf_bias_arr[i]
            if hb is not None and not (isinstance(hb, float) and math.isnan(hb)):
                bias = hb
        if bias is None and ema_arr is not None:
            e = ema_arr[i]
            if e is not None and not math.isnan(e):
                bias = 1.0 if c[i] >= e else -1.0
        if bias is not None:
            if direction == "long" and bias <= 0:
                return None
            if direction == "short" and bias >= 0:
                return None

    if direction == "long":
        if not (l[i] <= f886 + tol):        # price must reach the deep discount
            return None
        if l[i] < f100 - tol:               # broke the 100% → invalidated, no trade
            return None
    else:
        if not (h[i] >= f886 - tol):
            return None
        if h[i] > f100 + tol:
            return None

    zones = build_zones(swings, i, a, cfg)
    obs = find_order_blocks(df, atr_arr, i, cfg)
    conf = confluence_at(f886, direction, zones, obs, a, cfg)
    if conf["score"] < cfg.min_confluence:
        return None

    trigger = detect_trigger(df, i, direction, cfg)
    if trigger is None:
        return None

    entry = float(c[i])
    if direction == "long":
        stop = min(float(l[i]), f100) - cfg.stop_buf_atr * a
        risk = entry - stop
        if risk <= 0:
            return None
        fixed_targets = [entry + m * risk for m in cfg.target_r_multiples]
    else:
        stop = max(float(h[i]), f100) + cfg.stop_buf_atr * a
        risk = stop - entry
        if risk <= 0:
            return None
        fixed_targets = [entry - m * risk for m in cfg.target_r_multiples]

    # Zone-to-zone target: nearest opposing zone beyond a minimum distance.
    z2z = _next_zone_target(entry, direction, zones, a)

    return {
        "i": i,
        "setup": f"88.6_{trigger}_confluence",
        "trigger": trigger,
        "dir": direction,
        "entry": entry,
        "stop": float(stop),
        "risk": float(risk),
        "fib_886": float(f886),
        "fib_100": float(f100),
        "confluence": conf["score"],
        "confluence_refs": conf["refs"],
        "fixed_targets": [float(t) for t in fixed_targets],
        "r_multiples": list(cfg.target_r_multiples),
        "zone_to_zone_target": (float(z2z) if z2z is not None else None),
    }


def _next_zone_target(entry: float, direction: str, zones: list[dict], atr_now: float):
    min_dist = atr_now * 1.0
    if direction == "long":
        cands = [z["lo"] for z in zones if z["lo"] > entry + min_dist]
        return min(cands) if cands else None
    cands = [z["hi"] for z in zones if z["hi"] < entry - min_dist]
    return max(cands) if cands else None


# ── Shared helpers for additional setups ────────────────────────────────────────

def _htf_blocked(direction: str, i: int, c, ema_arr, htf_bias_arr, cfg: DetectConfig) -> bool:
    """True if the HTF bias gate rejects a trade in this direction."""
    if not cfg.htf_filter:
        return False
    bias = None
    if htf_bias_arr is not None:
        hb = htf_bias_arr[i]
        if not (isinstance(hb, float) and math.isnan(hb)):
            bias = hb
    if bias is None and ema_arr is not None:
        e = ema_arr[i]
        if not math.isnan(e):
            bias = 1.0 if c[i] >= e else -1.0
    if bias is None:
        return False
    return (direction == "long" and bias <= 0) or (direction == "short" and bias >= 0)


def _make_setup(name, trigger, direction, entry, stop, i, zones, atr_now,
                conf_score, conf_refs, cfg, fib_886=None, fib_100=None):
    """Assemble a setup dict with risk, fixed-R targets, and zone-to-zone target.
    Schema matches detect_invitation so the backtester/live path treat them uniformly."""
    if direction == "long":
        risk = entry - stop
        if risk <= 0:
            return None
        fixed = [entry + m * risk for m in cfg.target_r_multiples]
    else:
        risk = stop - entry
        if risk <= 0:
            return None
        fixed = [entry - m * risk for m in cfg.target_r_multiples]
    z2z = _next_zone_target(entry, direction, zones, atr_now)
    return {
        "i": i, "setup": name, "trigger": trigger, "dir": direction,
        "entry": float(entry), "stop": float(stop), "risk": float(risk),
        "fib_886": fib_886, "fib_100": fib_100,
        "confluence": int(conf_score), "confluence_refs": conf_refs,
        "fixed_targets": [float(t) for t in fixed],
        "r_multiples": list(cfg.target_r_multiples),
        "zone_to_zone_target": (float(z2z) if z2z is not None else None),
    }


def detect_last_kiss(df, swings, atr_arr, i, cfg, ema_arr=None, htf_bias_arr=None):
    """Breakout & retest: price breaks a zone, then returns to 'kiss' it goodbye and
    continues. Bullish = resistance broken up, retested from above with a bull trigger."""
    a = atr_arr[i]
    if a is None or math.isnan(a) or a <= 0:
        return None
    o, h, l, c = ohlc_arrays(df)
    tol = a * cfg.zone_tol_atr
    # Retest candle must be significant (strength filter), not a tiny indecision bar.
    if (h[i] - l[i]) < cfg.last_kiss_min_range_atr * a:
        return None
    zones = build_zones(swings, i, a, cfg)
    lb = cfg.last_kiss_lookback
    for z in zones:
        if z["touches"] < cfg.last_kiss_min_touches:   # only retests of MATURED zones
            continue
        broke_up = any(c[j] > z["hi"] + tol for j in range(max(0, i - lb), i))
        if broke_up and (z["lo"] - tol) <= l[i] <= (z["hi"] + tol) and c[i] > z["hi"]:
            if _htf_blocked("long", i, c, ema_arr, htf_bias_arr, cfg):
                continue
            trig = detect_trigger(df, i, "long", cfg)
            if not trig:
                continue
            return _make_setup(f"last_kiss_{trig}", trig, "long", c[i],
                               z["lo"] - cfg.stop_buf_atr * a, i, zones, a,
                               min(100, 60 + z["score"] // 5),
                               [f"retest zone[{z['lo']:.4g}-{z['hi']:.4g}]x{z['touches']}"], cfg)
        broke_dn = any(c[j] < z["lo"] - tol for j in range(max(0, i - lb), i))
        if broke_dn and (z["lo"] - tol) <= h[i] <= (z["hi"] + tol) and c[i] < z["lo"]:
            if _htf_blocked("short", i, c, ema_arr, htf_bias_arr, cfg):
                continue
            trig = detect_trigger(df, i, "short", cfg)
            if not trig:
                continue
            return _make_setup(f"last_kiss_{trig}", trig, "short", c[i],
                               z["hi"] + cfg.stop_buf_atr * a, i, zones, a,
                               min(100, 60 + z["score"] // 5),
                               [f"retest zone[{z['lo']:.4g}-{z['hi']:.4g}]x{z['touches']}"], cfg)
    return None


def detect_midpoint(df, swings, atr_arr, i, cfg, ema_arr=None, htf_bias_arr=None):
    """50% equilibrium entry: price taps the midpoint of a fresh (unmitigated as of the
    prior bar) order block in the OB's direction, with a confirming trigger candle."""
    a = atr_arr[i]
    if a is None or math.isnan(a) or a <= 0:
        return None
    o, h, l, c = ohlc_arrays(df)
    tol = a * cfg.zone_tol_atr
    zones = build_zones(swings, i, a, cfg)
    obs = find_order_blocks(df, atr_arr, i - 1, cfg)   # mitigation as of i-1; tap happens at i
    for ob in obs:
        if ob["mitigated"]:
            continue
        mid = ob["mid"]
        if ob["dir"] == "bull" and (ob["lo"] - tol) <= l[i] <= (mid + tol):
            if _htf_blocked("long", i, c, ema_arr, htf_bias_arr, cfg):
                continue
            trig = detect_trigger(df, i, "long", cfg)
            if not trig:
                continue
            return _make_setup(f"midpoint_{trig}", trig, "long", c[i],
                               ob["lo"] - cfg.stop_buf_atr * a, i, zones, a, 70,
                               [f"OB_mid[{mid:.4g}]"], cfg)
        if ob["dir"] == "bear" and (mid - tol) <= h[i] <= (ob["hi"] + tol):
            if _htf_blocked("short", i, c, ema_arr, htf_bias_arr, cfg):
                continue
            trig = detect_trigger(df, i, "short", cfg)
            if not trig:
                continue
            return _make_setup(f"midpoint_{trig}", trig, "short", c[i],
                               ob["hi"] + cfg.stop_buf_atr * a, i, zones, a, 70,
                               [f"OB_mid[{mid:.4g}]"], cfg)
    return None


# detect_midpoint is DISABLED by default: validated-dead (0/26 buckets survived
# out-of-sample, median -0.14R). Kept defined and registered so it can be opted back
# in for research (e.g. from the dashboard), but it is excluded from the live default.
_DETECTORS = (detect_invitation, detect_last_kiss)

# Friendly name → detector. Lets callers (backtester, dashboard) pick which setups
# ("strategies") to test by name without importing the functions directly.
DETECTOR_REGISTRY = {
    "invitation": detect_invitation,   # 88.6 coordinate + confluence + trigger
    "last_kiss":  detect_last_kiss,    # breakout & retest ("kiss goodbye")
    "midpoint":   detect_midpoint,     # 50% OB equilibrium (disabled by default)
}
DEFAULT_DETECTOR_NAMES = ("invitation", "last_kiss")


def resolve_detectors(setups=None):
    """Map a list of setup names to detector functions. None/empty → the live default."""
    if not setups:
        return _DETECTORS
    fns = []
    for name in setups:
        fn = DETECTOR_REGISTRY.get(str(name).strip().lower())
        if fn and fn not in fns:
            fns.append(fn)
    return tuple(fns) or _DETECTORS


def detect_all(df, swings, atr_arr, i, cfg, ema_arr=None, htf_bias_arr=None, detectors=None):
    """Try every selected setup family at bar i; return the highest-confluence one (one
    position at a time). Each family emits a distinct 'setup' name so they bucket
    separately. `detectors` defaults to the live default set (_DETECTORS)."""
    best = None
    for fn in (detectors or _DETECTORS):
        s = fn(df, swings, atr_arr, i, cfg, ema_arr, htf_bias_arr)
        if s and (best is None or s["confluence"] > best["confluence"]):
            best = s
    return best
