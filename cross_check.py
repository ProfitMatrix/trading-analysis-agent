"""
Cross-source check: one execution feed, several context feeds.

The EXECUTION feed (your MT5 broker) is the only source of numbers you act on:
entry, SL, TP, zones, levels, charts, plan tracking and the signal log all come
from it. This module fetches the other feeds alongside it as CONTEXT only:

  spot     Twelve Data spot (forex / metals / crypto). It should sit within a
           few pips of the broker, so a large gap means one feed is bad.
  futures  yfinance futures or cash index (GC=F, ^NDX, EURUSD=X ...). The gap
           to the broker is structural (futures basis or CFD fair value), so it
           is reported, not flagged. These feeds also carry REAL exchange volume,
           which broker CFDs don't have (MT5 "volume" is just a tick count).

For each context feed it reports the price gap to the broker and whether that
feed's trend reads the same direction. Context prices are never passed to the
model as levels; the prompt block says so explicitly.
"""
import numpy as np
import pandas as pd

import twelvedata as td
from config import TWELVE_DATA_KEY
from market_data import _add_indicators, _asset_class, _yf_ticker
from trend_bias import trend_bias

# Max normal gap between Twelve Data spot and the broker, in percent. Beyond this
# one of the two feeds is stale or wrong.
_SPOT_TOLERANCE = {"forex": 0.05, "metal": 0.15, "crypto": 0.5, "index": 0.5, "stock": 0.5}
# A futures/cash gap this big means a wrong symbol mapping or a stale quote, not basis.
_FUTURES_SANITY = 3.0


def _direction(score: int) -> str:
    return "bull" if score >= 25 else "bear" if score <= -25 else "neutral"


def _agreement(exec_dir: str, feed_dir: str) -> str:
    if exec_dir == feed_dir:
        return "agree"
    if "neutral" in (exec_dir, feed_dir):
        return "mixed"
    return "conflict"


def _trend_of(symbol: str, frames: dict) -> dict | None:
    frames = {tf: _add_indicators(df) for tf, df in frames.items() if df is not None and len(df) >= 60}
    if not frames:
        return None
    tr = trend_bias(symbol, frames)
    return tr if tr.get("available") else None


def _spot_feed(symbol: str) -> dict | None:
    """Twelve Data spot: 4H + 1D only, to stay inside the 8 calls/min free tier."""
    if not TWELVE_DATA_KEY:
        return None
    frames = {tf: td.fetch_series(symbol, tf, outputsize=500) for tf in ("4h", "1d")}
    last = next((f for f in (frames["4h"], frames["1d"]) if f is not None and not f.empty), None)
    if last is None:
        return None
    return {"name": "spot", "ticker": f"Twelve Data {td.to_td_symbol(symbol)}",
            "price": float(last["Close"].iloc[-1]), "trend": _trend_of(symbol, frames), "frames": frames}


def _futures_feed(symbol: str) -> dict | None:
    """yfinance futures / cash index: 1H (resampled to 4H too) + 1D."""
    t, ticker = _yf_ticker(symbol)
    if t is None:
        return None
    try:
        h1 = t.history(interval="1h", period="730d")
        d1 = t.history(interval="1d", period="5y")
    except Exception:
        return None
    if d1 is None or d1.empty:
        return None
    h4 = None
    if h1 is not None and not h1.empty:
        h4 = (h1.resample("4h").agg({"Open": "first", "High": "max", "Low": "min",
                                     "Close": "last", "Volume": "sum"}).dropna())
    frames = {"1h": h1 if h1 is not None and not h1.empty else None, "4h": h4, "1d": d1}
    try:
        price = float(t.fast_info.last_price or 0) or float(d1["Close"].iloc[-1])
    except Exception:
        price = float(d1["Close"].iloc[-1])
    return {"name": "futures", "ticker": ticker, "price": price,
            "trend": _trend_of(symbol, {k: v for k, v in frames.items() if v is not None}),
            "frames": frames}


def _volume_read(d1: pd.DataFrame | None) -> dict | None:
    """Real exchange volume: last COMPLETED day vs its 20-day average."""
    if d1 is None or "Volume" not in d1.columns or len(d1) < 22:
        return None
    vol = d1["Volume"].iloc[:-1]  # drop today's partial bar
    if vol.tail(20).sum() <= 0:
        return None  # forex on yfinance has no volume
    avg = float(vol.tail(21).iloc[:-1].mean())
    last = float(vol.iloc[-1])
    if avg <= 0 or np.isnan(avg):
        return None
    ratio = round(last / avg, 2)
    read = "expanding" if ratio >= 1.3 else "drying up" if ratio <= 0.7 else "normal"
    return {"ratio": ratio, "read": read}


def cross_check(symbol: str, exec_raw: dict, exec_trend: dict | None) -> dict:
    """Compare the execution feed with the context feeds for one symbol."""
    ac = _asset_class(symbol)
    exec_price = exec_raw.get("current_price")
    out = {"symbol": symbol, "exec_source": exec_raw.get("current_price_source") or "none",
           "exec_price": exec_price, "fallback": bool(exec_raw.get("execution_fallback")),
           "feeds": [], "volume": None, "flags": [], "consensus": "n/a"}
    if not exec_price:
        out["flags"].append("no execution price")
        return out

    exec_dir = _direction(exec_trend["score"]) if exec_trend and exec_trend.get("available") else None
    feeds = []
    if ac in ("forex", "metal", "crypto"):
        feeds.append(_spot_feed(symbol))
    feeds.append(_futures_feed(symbol))

    for f in filter(None, feeds):
        gap = f["price"] - exec_price
        gap_pct = round(gap / exec_price * 100, 3)
        tr = f["trend"]
        row = {"name": f["name"], "ticker": f["ticker"], "price": f["price"],
               "gap": gap, "gap_pct": gap_pct,
               "trend_label": tr["label"] if tr else None,
               "trend_score": tr["score"] if tr else None,
               "agreement": _agreement(exec_dir, _direction(tr["score"])) if (tr and exec_dir) else "n/a"}
        out["feeds"].append(row)

        if f["name"] == "spot" and abs(gap_pct) > _SPOT_TOLERANCE.get(ac, 0.5):
            out["flags"].append(f"spot feed is {gap_pct:+.2f}% off the broker; one feed is stale or wrong")
        if f["name"] == "futures":
            if abs(gap_pct) > _FUTURES_SANITY:
                out["flags"].append(f"{f['ticker']} is {gap_pct:+.2f}% off the broker; check the symbol mapping")
            out["volume"] = _volume_read(f["frames"].get("1d"))

    votes = [r["agreement"] for r in out["feeds"] if r["agreement"] != "n/a"]
    if not votes:
        out["consensus"] = "n/a"
    elif "conflict" in votes:
        out["consensus"] = "conflict"
    elif all(v == "agree" for v in votes):
        out["consensus"] = "confirmed"
    else:
        out["consensus"] = "mixed"
    return out


def cross_check_all(raw_data_map: dict, trends: dict) -> dict:
    out = {}
    for sym, raw in raw_data_map.items():
        try:
            out[sym] = cross_check(sym, raw, (trends or {}).get(sym))
        except Exception as e:
            out[sym] = {"symbol": sym, "feeds": [], "volume": None, "consensus": "n/a",
                        "flags": [f"cross-check failed: {e}"], "exec_source": raw.get("current_price_source"),
                        "exec_price": raw.get("current_price"), "fallback": bool(raw.get("execution_fallback"))}
    return out


def feed_line(c: dict) -> str:
    """One-line plain-text summary, used in the prompt and the console."""
    parts = []
    for r in c.get("feeds", []):
        tr = f"{r['trend_label']} ({r['trend_score']:+d}) {r['agreement']}" if r["trend_label"] else "trend n/a"
        parts.append(f"{r['ticker']} gap {r['gap_pct']:+.2f}%, {tr}")
    if c.get("volume"):
        v = c["volume"]
        parts.append(f"real volume {v['read']} ({v['ratio']}x 20-day avg)")
    return "; ".join(parts) if parts else "no context feeds available"


def format_cross_block(checks: dict) -> str:
    if not checks:
        return ""
    lines = [
        "CROSS-SOURCE CHECK",
        "The EXECUTION feed is the broker's own price (MT5). Every price you write (entry, SL, TP,",
        "levels, zones, invalidation) must come from the execution-feed data above. The context",
        "feeds below are for confirmation only. Never quote their prices: futures and cash-index",
        "prices sit at a different level from the broker's CFD. If a context feed's trend conflicts",
        "with the execution feed, say so on the card and count it against confluence (not a veto).",
        "Expanding real volume at a level strengthens it; drying-up volume weakens a breakout read.",
        "",
    ]
    for sym, c in checks.items():
        src = c.get("exec_source")
        warn = "  ⚠ APPROXIMATE: MT5 unavailable, not broker prices" if c.get("fallback") else ""
        lines.append(f"{sym}: execution {src} @ {c.get('exec_price')}{warn} -> {c['consensus'].upper()}")
        lines.append(f"  {feed_line(c)}")
        for fl in c.get("flags", []):
            lines.append(f"  ⚠ {fl}")
    return "\n".join(lines)
