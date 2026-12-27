"""
Deep, PINNED historical data for backtesting — separate from live get_market_data.

Backtests need depth + reproducibility, not realtime freshness. yfinance returns
~13k–17k 1H bars for FX/metal/crypto and ~5k for indices (the live path caps FX/crypto
intraday at 500 via TwelveData). Pinning one source also makes the playbook reproducible
run-to-run, instead of drifting with the live primary/fallback choice.

Same dict shape as get_market_data (asset_class + per-tf OHLCV DataFrames), so the
backtester is source-agnostic. 4H is resampled from 1H.
"""

import warnings
import yfinance as yf

from market_data import _yf_candidates, _asset_class

warnings.filterwarnings("ignore")

_INTRADAY_PERIOD = "730d"   # yfinance hard cap for 1h granularity


def _yf_fetch(cands, interval, period):
    for c in cands:
        try:
            df = yf.Ticker(c).history(interval=interval, period=period)
            if df is not None and not df.empty:
                return df, c
        except Exception:
            continue
    return None, None


def get_backtest_data(symbol: str, tfs=("1h", "4h", "1d")) -> dict:
    cands = _yf_candidates(symbol)
    out = {"symbol": symbol, "asset_class": _asset_class(symbol), "sources": {}}

    base1h = None
    if "1h" in tfs or "4h" in tfs:
        base1h, c = _yf_fetch(cands, "1h", _INTRADAY_PERIOD)
        if "1h" in tfs and base1h is not None:
            out["1h"] = base1h.copy()
            out["sources"]["1h"] = f"yfinance:{c}"

    if "4h" in tfs and base1h is not None:
        r = (base1h.resample("4h")
             .agg({"Open": "first", "High": "max", "Low": "min",
                   "Close": "last", "Volume": "sum"})
             .dropna())
        out["4h"] = r
        out["sources"]["4h"] = "yfinance:1h->4h"

    for tf, interval in (("1d", "1d"), ("1wk", "1wk")):
        if tf in tfs:
            df, c = _yf_fetch(cands, interval, "max")
            if df is not None:
                out[tf] = df
                out["sources"][tf] = f"yfinance:{c}"

    return out
