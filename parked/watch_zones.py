"""
Watch Zones (Phase 5) — the price levels the pipeline is waiting to reach.

live_setups.detect_live_setups() only surfaces a setup once its trigger candle has
actually CLOSED — i.e. it's LIVE, actionable right now. This module surfaces the step
before that: structurally valid zones (the 88.6 Golden Fib coordinate with confluence,
or a broken zone awaiting its Last Kiss retest) that price hasn't reached yet, or has
just reached without a confirming trigger candle yet.

Two states:
  PENDING — price hasn't reached the zone. Nothing to do but watch.
  ARMED   — price is IN the zone right now. Wait for a Kangaroo Tail / Big Shadow
            trigger candle to CLOSE before treating it as an entry.

Nothing here is a trade signal by itself — it's what to put a resting alert on.
Reuses the exact same no-lookahead primitives the live/backtest path uses, so a
zone shown here is only ever one it would actually have traded if triggered.
"""
import pandas as pd

from structure import (
    DetectConfig, find_swings, atr, ema, htf_bias_array, ohlc_arrays,
    latest_leg, fib_886_100, build_zones, find_order_blocks, confluence_at,
    _htf_blocked,
)
from backtester import MIN_BARS

_DEFAULT_TFS = ("1h", "4h", "1d")


def _invitation_zone(df, swings, atr_arr, i, cfg, ema_arr, htf_bias_arr) -> dict | None:
    a = atr_arr[i]
    if a is None or pd.isna(a) or a <= 0:
        return None
    leg = latest_leg(swings, i)
    if leg is None:
        return None
    direction = leg["dir"]

    o, h, l, c = ohlc_arrays(df)
    if _htf_blocked(direction, i, c, ema_arr, htf_bias_arr, cfg):
        return None

    f886, f100 = fib_886_100(leg)
    zones = build_zones(swings, i, a, cfg)
    obs = find_order_blocks(df, atr_arr, i, cfg)
    conf = confluence_at(f886, direction, zones, obs, a, cfg)
    if conf["score"] < cfg.min_confluence:
        return None

    tol = a * cfg.zone_tol_atr
    price = float(c[i])
    tapped = (l[i] <= f886 + tol) if direction == "long" else (h[i] >= f886 - tol)
    invalidated = (l[i] < f100 - tol) if direction == "long" else (h[i] > f100 + tol)
    if invalidated:
        return None

    if direction == "long":
        stop = min(float(l[i]), f100) - cfg.stop_buf_atr * a
    else:
        stop = max(float(h[i]), f100) + cfg.stop_buf_atr * a

    dist = abs(price - f886)
    return {
        "setup": "88.6_confluence", "dir": direction,
        "status": "ARMED" if tapped else "PENDING",
        "level": float(f886), "invalidation": float(f100), "illustrative_stop": float(stop),
        "distance": dist, "distance_pct": round(dist / price * 100, 3) if price else None,
        "confluence": conf["score"], "confluence_refs": conf["refs"],
        "note": ("Price is IN the zone — wait for a Kangaroo Tail / Big Shadow trigger "
                 "candle to CLOSE before entering."
                 if tapped else
                 f"Hasn't reached the 88.6 coordinate yet — {dist:.6g} away."),
    }


def _last_kiss_zone(df, swings, atr_arr, i, cfg, ema_arr, htf_bias_arr) -> dict | None:
    a = atr_arr[i]
    if a is None or pd.isna(a) or a <= 0:
        return None
    o, h, l, c = ohlc_arrays(df)
    tol = a * cfg.zone_tol_atr
    lb = cfg.last_kiss_lookback
    zones = build_zones(swings, i, a, cfg)
    price = float(c[i])

    best = None
    for z in zones:
        if z["touches"] < cfg.last_kiss_min_touches:
            continue
        in_zone = (z["lo"] - tol) <= price <= (z["hi"] + tol)
        if in_zone:
            continue  # already retesting — that's live_setups' job once a trigger fires

        broke_up = any(c[j] > z["hi"] + tol for j in range(max(0, i - lb), i + 1))
        broke_dn = any(c[j] < z["lo"] - tol for j in range(max(0, i - lb), i + 1))

        if broke_up and price > z["hi"] and not _htf_blocked("long", i, c, ema_arr, htf_bias_arr, cfg):
            dist = abs(price - z["hi"])
            cand = {
                "setup": "last_kiss_retest", "dir": "long", "status": "PENDING",
                "level": float(z["hi"]), "illustrative_stop": float(z["lo"] - cfg.stop_buf_atr * a),
                "distance": dist, "distance_pct": round(dist / price * 100, 3) if price else None,
                "confluence": min(100, 60 + z["score"] // 5),
                "confluence_refs": [f"broken zone[{z['lo']:.4g}-{z['hi']:.4g}]x{z['touches']}"],
                "note": f"Broke above this zone — watching for a retest of {z['hi']:.6g}-{z['lo']:.6g} to hold before continuing up.",
            }
            if best is None or cand["confluence"] > best["confluence"]:
                best = cand

        if broke_dn and price < z["lo"] and not _htf_blocked("short", i, c, ema_arr, htf_bias_arr, cfg):
            dist = abs(price - z["lo"])
            cand = {
                "setup": "last_kiss_retest", "dir": "short", "status": "PENDING",
                "level": float(z["lo"]), "illustrative_stop": float(z["hi"] + cfg.stop_buf_atr * a),
                "distance": dist, "distance_pct": round(dist / price * 100, 3) if price else None,
                "confluence": min(100, 60 + z["score"] // 5),
                "confluence_refs": [f"broken zone[{z['lo']:.4g}-{z['hi']:.4g}]x{z['touches']}"],
                "note": f"Broke below this zone — watching for a retest of {z['lo']:.6g}-{z['hi']:.6g} to hold before continuing down.",
            }
            if best is None or cand["confluence"] > best["confluence"]:
                best = cand
    return best


def detect_watch_zones(raw_data_map: dict, tfs=_DEFAULT_TFS, cfg: DetectConfig = None) -> list:
    """For each (symbol, timeframe), find the nearest structurally valid zone price
    hasn't finished acting on yet. One entry per (symbol, tf) — the higher-confluence
    of the 88.6 coordinate or a Last Kiss retest. Sorted ARMED-first, then by confluence."""
    cfg = cfg or DetectConfig()
    out = []
    for sym, data in raw_data_map.items():
        if not isinstance(data, dict):
            continue
        for tf in tfs:
            df = data.get(tf)
            if not isinstance(df, pd.DataFrame) or len(df) < MIN_BARS:
                continue
            swings = find_swings(df, cfg.swing_left, cfg.swing_right)
            atr_arr = atr(df, cfg.atr_period)
            ema_arr = ema(df, cfg.htf_ema)
            htf_bias = htf_bias_array(df, tf, cfg)
            i = len(df) - 1

            inv = _invitation_zone(df, swings, atr_arr, i, cfg, ema_arr, htf_bias)
            kiss = _last_kiss_zone(df, swings, atr_arr, i, cfg, ema_arr, htf_bias)
            best = inv if (inv and (not kiss or inv["confluence"] >= kiss["confluence"])) else kiss
            if best:
                best.update(pair=sym, tf=tf, entry_ts=str(df.index[i]))
                out.append(best)

    out.sort(key=lambda z: (0 if z["status"] == "ARMED" else 1, -z["confluence"]))
    return out
