"""
Deterministic multi-timeframe trend bias.

Headline sentiment (sentiment.py) says nothing about price direction, so a pair
in a clean 4H/1D downtrend still read "Neutral". This scores the trend straight
from the price data — EMA stack/slope, swing structure, MACD, RSI, ADX — and
weights the higher timeframes most. No AI call: same inputs, same answer.

Score is -100 (max bearish) .. +100 (max bullish).
"""
import numpy as np
import pandas as pd

# Higher timeframes carry the trend; 1H is just timing.
_TF_WEIGHTS = {"1wk": 1.0, "1d": 3.0, "4h": 2.5, "1h": 1.0}
_PIVOT_BARS = 3        # bars each side that make a swing high/low
_SLOPE_BARS = 10       # EMA-50 slope lookback
_MAX_RAW    = 11.0     # sum of the largest possible component scores below
_HTF_AGREE  = 30       # floor for the composite when 4H and 1D agree


def _swings(df: pd.DataFrame, n: int = _PIVOT_BARS) -> tuple[list, list]:
    """Pivot highs/lows over the last ~150 bars, oldest first."""
    d = df.tail(150)
    h, l = d["High"].to_numpy(), d["Low"].to_numpy()
    highs, lows = [], []
    for i in range(n, len(d) - n):
        if h[i] == h[i - n:i + n + 1].max():
            highs.append(h[i])
        if l[i] == l[i - n:i + n + 1].min():
            lows.append(l[i])
    return highs, lows


def _structure(df: pd.DataFrame) -> tuple[float, str]:
    highs, lows = _swings(df)
    if len(highs) < 2 or len(lows) < 2:
        return 0.0, ""
    hh, hl = highs[-1] > highs[-2], lows[-1] > lows[-2]
    if hh and hl:
        return 2.0, "higher highs + higher lows"
    if not hh and not hl:
        return -2.0, "lower highs + lower lows"
    return 0.0, ""


def _score_tf(df: pd.DataFrame) -> dict | None:
    need = ("Close", "High", "Low", "EMA_50", "EMA_200")
    if df is None or len(df) < 60 or any(c not in df.columns for c in need):
        return None
    last = df.iloc[-1]
    close, e50, e200 = (float(last[c]) for c in ("Close", "EMA_50", "EMA_200"))
    if any(np.isnan(v) for v in (close, e50, e200)):
        return None

    raw, why = 0.0, []

    def add(pts: float, text: str):
        nonlocal raw
        raw += pts
        if text:
            why.append(text)

    add(2.0 if close > e50 else -2.0, f"price {'above' if close > e50 else 'below'} 50 EMA")
    add(2.0 if close > e200 else -2.0, f"price {'above' if close > e200 else 'below'} 200 EMA")
    add(1.5 if e50 > e200 else -1.5, f"50 EMA {'above' if e50 > e200 else 'below'} 200 EMA")

    e9, e21 = last.get("EMA_9"), last.get("EMA_21")
    if e9 is not None and e21 is not None and not (np.isnan(e9) or np.isnan(e21)):
        if close > e9 > e21 > e50 > e200:
            add(1.0, "full bullish EMA stack")
        elif close < e9 < e21 < e50 < e200:
            add(-1.0, "full bearish EMA stack")

    # EMA-50 slope, measured against ATR so it means the same thing on every pair.
    atr = last.get("ATR")
    prior50 = df["EMA_50"].iloc[-1 - _SLOPE_BARS]
    if atr is not None and not np.isnan(atr) and atr > 0 and not np.isnan(prior50):
        slope = (e50 - float(prior50)) / float(atr)
        if slope > 0.3:
            add(1.5, "50 EMA rising")
        elif slope < -0.3:
            add(-1.5, "50 EMA falling")

    pts, txt = _structure(df)
    add(pts, txt)

    macd_h = last.get("MACD_hist")
    if macd_h is not None and not np.isnan(macd_h) and macd_h != 0:
        add(1.0 if macd_h > 0 else -1.0, f"MACD {'bullish' if macd_h > 0 else 'bearish'}")

    rsi = last.get("RSI")
    if rsi is not None and not np.isnan(rsi):
        if rsi > 55:
            add(0.5, "")
        elif rsi < 45:
            add(-0.5, "")

    # A trend in a ranging market is weaker evidence.
    adx = last.get("ADX")
    if adx is not None and not np.isnan(adx) and adx < 20:
        raw *= 0.7
        why.append(f"ADX {adx:.0f} (weak trend)")

    return {"score": int(round(max(-100, min(100, raw / _MAX_RAW * 100)))), "why": why}


def _label(score: int) -> str:
    if score >= 60:  return "Strongly Bullish"
    if score >= 25:  return "Bullish"
    if score <= -60: return "Strongly Bearish"
    if score <= -25: return "Bearish"
    return "Neutral"


def trend_bias(symbol: str, raw: dict) -> dict:
    """Weighted trend read for one symbol. `raw` is the {tf: DataFrame} map from market data."""
    per_tf = {}
    for tf in _TF_WEIGHTS:
        res = _score_tf(raw.get(tf))
        if res:
            per_tf[tf] = res

    if not per_tf:
        return {"symbol": symbol, "available": False, "label": None, "score": 0,
                "per_tf": {}, "reasons": []}

    wsum = sum(_TF_WEIGHTS[tf] for tf in per_tf)
    score = int(round(sum(r["score"] * _TF_WEIGHTS[tf] for tf, r in per_tf.items()) / wsum))

    reasons = []
    d1, h4 = per_tf.get("1d"), per_tf.get("4h")
    if d1 and h4 and d1["score"] * h4["score"] > 0 and min(abs(d1["score"]), abs(h4["score"])) >= 25:
        # 4H and 1D agree — that is a trend, whatever the lower timeframe is doing.
        sign = 1 if d1["score"] > 0 else -1
        if abs(score) < _HTF_AGREE:
            score = sign * _HTF_AGREE
        reasons.append(f"4H and 1D agree {'bullish' if sign > 0 else 'bearish'}")

    for tf in ("1d", "4h", "1h"):
        if tf in per_tf:
            reasons.append(f"{tf.upper()} {per_tf[tf]['score']:+d}: " + ", ".join(per_tf[tf]["why"][:4]))

    return {"symbol": symbol, "available": True, "label": _label(score), "score": score,
            "per_tf": per_tf, "reasons": reasons}


def trend_bias_all(raw_data_map: dict) -> dict:
    """{symbol: trend_bias(...)} for every symbol in the raw data map."""
    out = {}
    for sym, raw in raw_data_map.items():
        try:
            out[sym] = trend_bias(sym, raw)
        except Exception as e:
            out[sym] = {"symbol": sym, "available": False, "label": None, "score": 0,
                        "per_tf": {}, "reasons": [], "error": str(e)}
    return out


def format_trend_block(trends: dict) -> str:
    """Prompt section for the analyst."""
    if not trends:
        return ""
    lines = []
    for sym, t in trends.items():
        if not t.get("available"):
            lines.append(f"--- {sym} --- trend data unavailable")
            continue
        lines.append(f"--- {sym} --- {t['label'].upper()} ({t['score']:+d}/100)")
        lines.extend(f"  {r}" for r in t["reasons"])
    return (
        "COMPUTED TREND BIAS (rules-based, from price data — not headlines)\n"
        "===================================================================\n"
        + "\n".join(lines)
        + "\n\nRules for using this:\n"
        "- Trade Bias in SECTION 2 must follow this reading. A pair whose 4H and 1D are both\n"
        "  bearish is BEARISH, not Neutral; likewise bullish.\n"
        "- Only call a pair Neutral if this reading is Neutral. If you disagree with it, say\n"
        "  so explicitly and cite the price-structure evidence.\n"
        "- A lower-timeframe bounce inside a higher-timeframe trend is a counter-trend\n"
        "  move, not a change of bias.\n"
    )
