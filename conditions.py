"""
Directional confirmation conditions for the strategy discovery engine.

These are secondary confirmations only. Structure still comes first:
the discovery engine requires a valid Grid Archive structural setup/retest before
any three-condition combination can qualify.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


Direction = str
ConditionFn = Callable[[pd.DataFrame, int, Direction, dict], bool]


@dataclass(frozen=True)
class Condition:
    name: str
    description: str
    fn: ConditionFn


def _sign(direction: Direction) -> int:
    return 1 if direction == "long" else -1


def _v(df: pd.DataFrame, col: str, i: int, default=np.nan):
    try:
        return df[col].iloc[i]
    except Exception:
        return default


def _bias_ok(ctx: dict, key: str, i: int, direction: Direction) -> bool:
    arr = ctx.get(key)
    if arr is None or i >= len(arr):
        return False
    val = arr[i]
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return False
    return int(val) == _sign(direction)


def _body_parts(df: pd.DataFrame, i: int):
    o, h, l, c = (_v(df, "Open", i), _v(df, "High", i), _v(df, "Low", i), _v(df, "Close", i))
    rng = h - l
    body = abs(c - o)
    lower = min(o, c) - l
    upper = h - max(o, c)
    return o, h, l, c, rng, body, lower, upper


def c_4h_bias(df, i, direction, ctx):
    return _bias_ok(ctx, "bias_4h", i, direction)


def c_1d_bias(df, i, direction, ctx):
    return _bias_ok(ctx, "bias_1d", i, direction)


def c_ema_9_21(df, i, direction, ctx):
    e9, e21 = _v(df, "EMA_9", i), _v(df, "EMA_21", i)
    return e9 > e21 if direction == "long" else e9 < e21


def c_price_ema50(df, i, direction, ctx):
    close, e50 = _v(df, "Close", i), _v(df, "EMA_50", i)
    return close > e50 if direction == "long" else close < e50


def c_rsi_extreme_turn(df, i, direction, ctx):
    if i < 1:
        return False
    r0, r1 = _v(df, "RSI", i - 1), _v(df, "RSI", i)
    return (r1 < 45 and r1 > r0) if direction == "long" else (r1 > 55 and r1 < r0)


def c_macd_hist(df, i, direction, ctx):
    hist = _v(df, "MACD_hist", i)
    return hist > 0 if direction == "long" else hist < 0


def c_adx_strength(df, i, direction, ctx):
    adx = _v(df, "ADX", i)
    return bool(pd.notna(adx) and adx >= 18)


def c_stoch_cross(df, i, direction, ctx):
    if i < 1:
        return False
    k0, d0 = _v(df, "STOCH_k", i - 1), _v(df, "STOCH_d", i - 1)
    k1, d1 = _v(df, "STOCH_k", i), _v(df, "STOCH_d", i)
    return (k0 <= d0 and k1 > d1) if direction == "long" else (k0 >= d0 and k1 < d1)


def c_bollinger_rejection(df, i, direction, ctx):
    h, l, c = _v(df, "High", i), _v(df, "Low", i), _v(df, "Close", i)
    lower, upper = _v(df, "BB_lower", i), _v(df, "BB_upper", i)
    return (l <= lower and c > lower) if direction == "long" else (h >= upper and c < upper)


def c_volume_expansion(df, i, direction, ctx):
    vr = _v(df, "Vol_ratio", i)
    return bool(pd.notna(vr) and vr >= 1.10)


def c_atr_expansion(df, i, direction, ctx):
    atr = _v(df, "ATR", i)
    med = ctx.get("atr_median")
    if med is None or i >= len(med):
        return False
    return bool(pd.notna(atr) and pd.notna(med[i]) and atr > med[i])


def c_kangaroo_tail(df, i, direction, ctx):
    _, _, _, c, rng, body, lower, upper = _body_parts(df, i)
    if rng <= 0 or body > 0.34 * rng:
        return False
    return lower >= 0.50 * rng and upper <= 0.25 * rng if direction == "long" else upper >= 0.50 * rng and lower <= 0.25 * rng


def c_big_shadow_or_wammie(df, i, direction, ctx):
    if i < 2:
        return False
    o, h, l, c, rng, _, _, _ = _body_parts(df, i)
    widest = rng >= (df["High"].iloc[max(0, i - 9):i + 1] - df["Low"].iloc[max(0, i - 9):i + 1]).max()
    prev_lo = min(_v(df, "Open", i - 1), _v(df, "Close", i - 1))
    prev_hi = max(_v(df, "Open", i - 1), _v(df, "Close", i - 1))
    big_shadow = (widest and c > o and o <= prev_lo and c >= prev_hi) if direction == "long" else (widest and c < o and o >= prev_hi and c <= prev_lo)
    if big_shadow:
        return True
    # Simple Wammie/Moolah proxy: second rejection of a nearby swing extreme.
    prior_lows = df["Low"].iloc[max(0, i - 20):i]
    prior_highs = df["High"].iloc[max(0, i - 20):i]
    atr = _v(df, "ATR", i, 0)
    if direction == "long":
        return bool(len(prior_lows) and abs(l - prior_lows.min()) <= 0.5 * atr and c > o)
    return bool(len(prior_highs) and abs(h - prior_highs.max()) <= 0.5 * atr and c < o)


CONDITIONS: list[Condition] = [
    Condition("4h_bias_aligned", "4H bias aligned with trade direction", c_4h_bias),
    Condition("1d_bias_aligned", "1D bias aligned with trade direction", c_1d_bias),
    Condition("ema_9_21_aligned", "15M EMA 9/21 aligned", c_ema_9_21),
    Condition("price_ema50_aligned", "Price aligned with 15M EMA 50", c_price_ema50),
    Condition("rsi_extreme_turn", "RSI extreme and turning back", c_rsi_extreme_turn),
    Condition("macd_hist_aligned", "MACD histogram aligned", c_macd_hist),
    Condition("adx_strength", "ADX shows sufficient trend strength", c_adx_strength),
    Condition("stoch_cross", "Stochastic directional cross", c_stoch_cross),
    Condition("bollinger_rejection", "Bollinger Band rejection", c_bollinger_rejection),
    Condition("volume_expansion", "Tick-volume expansion", c_volume_expansion),
    Condition("atr_expansion", "ATR volatility expansion", c_atr_expansion),
    Condition("kangaroo_tail", "Kangaroo Tail trigger", c_kangaroo_tail),
    Condition("big_shadow_or_wammie", "Big Shadow or Wammie/Moolah trigger", c_big_shadow_or_wammie),
]
