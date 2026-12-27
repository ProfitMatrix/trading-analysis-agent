"""
Lower-timeframe entry scan.

The main report is driven by 1H/4H/1D. This looks at 1m/5m/15m/1h for the question
"is an entry on the table right now?": did a Bible trigger candle (Kangaroo Tail /
Big Shadow) just CLOSE at a higher-timeframe zone, and does it agree with the
trend bias? No AI call, no extra network calls (reuses the fetched data).
"""
import math

import pandas as pd

from structure import (
    DetectConfig, find_swings, atr, detect_trigger,
)

SCAN_TFS    = ("1h", "15m", "5m", "1m")   # highest first
ZONE_TFS    = ("1d", "4h", "1h")          # where the levels come from
MIN_BARS    = 60
CLOSED_BACK = 3                            # look at the last N CLOSED bars
NEAR_ATR    = 1.0                          # "at the zone" = within this many LTF ATRs
MAX_BAND_ATR = 0.8                        # widest a zone may be, in HTF ATRs
MIN_TOUCHES = 2
STOP_BUF    = 0.10                         # ATR beyond the trigger candle's wick


def _cluster(swings: list, atr_now: float, now_i: int, cfg: DetectConfig) -> list[dict]:
    """Group pivots into price bands no wider than MAX_BAND_ATR x ATR.

    structure.build_zones chains neighbouring pivots, which on a long trend merges
    them into one band thousands of points wide -- useless for 'is price at a level'.
    Capping the width keeps each zone a real level."""
    pts = sorted((x for x in swings if x["confirm_i"] <= now_i and x["i"] >= now_i - cfg.zone_lookback),
                 key=lambda x: x["price"])
    zones, cur = [], []
    for x in pts:
        if cur and x["price"] - cur[0]["price"] > MAX_BAND_ATR * atr_now:
            zones.append(cur)
            cur = []
        cur.append(x)
    if cur:
        zones.append(cur)
    out = []
    for members in zones:
        if len(members) < MIN_TOUCHES:
            continue
        prices = [m["price"] for m in members]
        out.append({"lo": min(prices), "hi": max(prices), "touches": len(members)})
    return out


def _htf_zones(data: dict, cfg: DetectConfig) -> list[dict]:
    """Zones from the HTFs, tagged with their timeframe, as price bands."""
    zones = []
    for tf in ZONE_TFS:
        df = data.get(tf)
        if not isinstance(df, pd.DataFrame) or len(df) < MIN_BARS:
            continue
        sw = find_swings(df, cfg.swing_left, cfg.swing_right)
        a = atr(df, cfg.atr_period)
        now_i = len(df) - 1
        if math.isnan(a[now_i]):
            continue
        zones += [{**z, "tf": tf} for z in _cluster(sw, a[now_i], now_i, cfg)]
    return zones


def _scan_tf(df: pd.DataFrame, tf: str, zones: list, trend_dir: str, cfg: DetectConfig) -> dict:
    n = len(df)
    a = atr(df, cfg.atr_period)
    # The last row is the still-forming candle on intraday feeds; judge closed bars only.
    last_closed = n - 2
    atr_now = a[last_closed]
    price = float(df["Close"].iloc[-1])
    out = {"tf": tf, "status": "NONE", "price": price}
    if math.isnan(atr_now) or atr_now <= 0:
        out["status"] = "NO DATA"
        return out

    # Nearest zone to current price, and which side of it we are on.
    def gap(z):
        return 0.0 if z["lo"] <= price <= z["hi"] else min(abs(price - z["lo"]), abs(price - z["hi"]))
    near = sorted(zones, key=gap)[:1]
    zone = near[0] if near else None
    if zone:
        out["zone"] = f"{zone['tf'].upper()} {zone['lo']:.6g}-{zone['hi']:.6g} (x{zone['touches']})"
        out["zone_dist_atr"] = round(gap(zone) / atr_now, 2)
    at_zone = bool(zone) and gap(zone) <= NEAR_ATR * atr_now

    for back in range(CLOSED_BACK):
        i = last_closed - back
        if i < 1:
            break
        for direction in ("long", "short"):
            pattern = detect_trigger(df, i, direction, cfg)
            if not pattern:
                continue
            lo, hi = float(df["Low"].iloc[i]), float(df["High"].iloc[i])
            # Was that candle itself at a zone? (price has since moved, so test the candle)
            hit = next((z for z in zones
                        if lo - NEAR_ATR * atr_now <= z["hi"] and hi + NEAR_ATR * atr_now >= z["lo"]), None)
            if not hit:
                continue
            entry = float(df["Close"].iloc[i])
            stop = lo - STOP_BUF * atr_now if direction == "long" else hi + STOP_BUF * atr_now
            risk = abs(entry - stop)
            # Target: nearest zone edge beyond entry in the trade direction.
            beyond = [z for z in zones if (z["lo"] > entry if direction == "long" else z["hi"] < entry)]
            tgt = None
            if beyond:
                z = min(beyond, key=lambda z: abs(z["lo" if direction == "long" else "hi"] - entry))
                tgt = z["lo"] if direction == "long" else z["hi"]
            aligned = trend_dir in ("neutral", "") or trend_dir == direction
            out.update(
                status="ENTRY PRESENT" if aligned else "COUNTER-TREND",
                dir=direction, pattern=pattern, bars_ago=back + 1, entry=entry, stop=stop,
                target=tgt, rr=round(abs(tgt - entry) / risk, 2) if tgt and risk > 0 else None,
                trigger_zone=f"{hit['tf'].upper()} {hit['lo']:.6g}-{hit['hi']:.6g} (x{hit['touches']})",
                closed_at=str(df.index[i]),
            )
            return out

    if at_zone:
        out["status"] = "AT ZONE - AWAITING TRIGGER"
    return out


def entry_scan(symbol: str, data: dict, trend: dict = None, cfg: DetectConfig = None) -> dict:
    cfg = cfg or DetectConfig()
    score = (trend or {}).get("score", 0) if (trend or {}).get("available") else 0
    trend_dir = "long" if score >= 25 else "short" if score <= -25 else "neutral"
    zones = _htf_zones(data, cfg)
    rows = []
    for tf in SCAN_TFS:
        df = data.get(tf)
        if not isinstance(df, pd.DataFrame) or len(df) < MIN_BARS:
            continue
        try:
            rows.append(_scan_tf(df, tf, zones, trend_dir, cfg))
        except Exception as e:
            rows.append({"tf": tf, "status": "ERROR", "error": str(e)})
    return {"symbol": symbol, "trend_dir": trend_dir, "rows": rows,
            "any_entry": any(r["status"] == "ENTRY PRESENT" for r in rows)}


def entry_scan_all(raw_data_map: dict, trends: dict = None) -> dict:
    out = {}
    for sym, data in raw_data_map.items():
        if isinstance(data, dict):
            out[sym] = entry_scan(sym, data, (trends or {}).get(sym))
    return out


def format_entry_block(scans: dict) -> str:
    """Prompt section: what the lower timeframes are showing right now."""
    if not scans:
        return ""
    lines = []
    for sym, sc in scans.items():
        lines.append(f"--- {sym} --- trend direction: {sc['trend_dir'].upper()}")
        for r in sc["rows"]:
            if r["status"] in ("ENTRY PRESENT", "COUNTER-TREND"):
                tgt = f"{r['target']:.6g}" if r.get("target") else "n/a"
                rr = f"{r['rr']}R" if r.get("rr") else "n/a"
                lines.append(
                    f"  {r['tf'].upper():>3} | {r['status']} | {r['dir'].upper()} {r['pattern']} closed "
                    f"{r['bars_ago']} bar(s) ago at {r['trigger_zone']} | entry {r['entry']:.6g} "
                    f"stop {r['stop']:.6g} target {tgt} ({rr})")
            else:
                z = f" | nearest zone {r['zone']}, {r['zone_dist_atr']} ATR away" if r.get("zone") else ""
                lines.append(f"  {r['tf'].upper():>3} | {r['status']}{z}")
    return (
        "LOWER-TIMEFRAME ENTRY SCAN (rules-based, closed candles only, valid at any time of day)\n"
        "====================================================================================\n"
        + "\n".join(lines)
        + "\n\nHow to use this:\n"
        "- ENTRY PRESENT = a trigger candle has CLOSED at a higher-timeframe zone in the direction of\n"
        "  the trend. Say so plainly, give the levels, and tell the trader how fresh it is (bars ago).\n"
        "- COUNTER-TREND = valid pattern against the 4H/1D bias: a bounce trade at best, size down.\n"
        "- AT ZONE - AWAITING TRIGGER = price is there but no closed trigger candle yet: give the\n"
        "  exact candle to wait for on that timeframe.\n"
        "- The target shown is only the NEXT zone edge. If its R is below ~1.5, say the entry is\n"
        "  technically present but poor value, and give a farther target from the zone map instead.\n"
        "- Lower-timeframe entries are unproven in the backtest (it covers 1H/4H/1D only).\n"
    )
