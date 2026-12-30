"""
MetaTrader 5 live data source (Phase 4).

Pulls OHLCV + the current bid/ask straight from a MetaTrader 5 terminal that's
already running and logged into a broker account on this machine — no separate
credentials needed, mt5.initialize() just attaches to it.

get_market_data() mirrors market_data.get_market_data()'s output shape exactly
(same dict keys, same per-timeframe indicator columns via the shared
_add_indicators helper) so it's a drop-in swap in the pipeline: build_summary(),
the R analyzer, chart generation and live-setup detection all consume it
without knowing which source produced it.
"""
import time

import pandas as pd
import MetaTrader5 as mt5

from config import MT5_SYMBOL_MAP
from market_data import _asset_class, _add_indicators, _tick_round

_TF_MAP = {
    "1m":  mt5.TIMEFRAME_M1,
    "5m":  mt5.TIMEFRAME_M5,
    "15m": mt5.TIMEFRAME_M15,
    "1h":  mt5.TIMEFRAME_H1,
    "4h":  mt5.TIMEFRAME_H4,
    "1d":  mt5.TIMEFRAME_D1,
    "1wk": mt5.TIMEFRAME_W1,
}
_BAR_COUNT = {"1m": 1500, "5m": 1500, "15m": 1500, "1h": 1500, "4h": 1000, "1d": 1500, "1wk": 520}

_initialized = False


def _ensure_init() -> bool:
    """Attach to the running terminal once per process; cheap to call again."""
    global _initialized
    if _initialized:
        return True
    _initialized = bool(mt5.initialize())
    return _initialized


def _empty(symbol: str, ac: str, note: str) -> dict:
    return {
        "symbol": symbol, "asset_class": ac, "sources": {},
        "data_quality": "none", "data_note": note,
        "current_price": None, "current_price_source": None, "divergence": None,
        "meta": {"name": symbol, "sector": "N/A", "currency": "N/A", "market_cap": None, "source": "none"},
    }


def _mt5_symbol(symbol: str) -> str:
    """Resolve a TradingView-style symbol to this broker's Market Watch name."""
    su = symbol.upper().split(":")[-1]
    mapped = MT5_SYMBOL_MAP.get(su, su)
    if mt5.symbol_select(mapped, True):
        return mapped
    if mapped != su and mt5.symbol_select(su, True):
        return su
    return mapped


_TF_SECONDS = {"1m": 60, "5m": 300, "15m": 900, "1h": 3600, "4h": 14400, "1d": 86400, "1wk": 604800}


def _server_offset_hours(tick) -> int:
    """Broker server time minus UTC, in whole hours (MT5 bar/tick times are server-local)."""
    if not tick or not tick.time or time.time() - tick.time > 3600 * 6:
        return 0  # no fresh tick (market closed) — can't infer reliably
    return round((tick.time - time.time()) / 3600)


def _is_stale(rates, tf: str, tick_time: int | None) -> bool:
    """True if the last bar ends well before the latest tick, i.e. the terminal handed
    back cached history it hasn't finished syncing (seen on M1 after a weekend)."""
    if not tick_time:
        return False
    last_open = int(rates[-1]["time"])
    return tick_time - last_open > 2 * _TF_SECONDS[tf] + 120


def _rates_df(mt5_sym: str, tf: str, tick_time: int | None = None) -> pd.DataFrame | None:
    rates = mt5.copy_rates_from_pos(mt5_sym, _TF_MAP[tf], 0, _BAR_COUNT[tf])
    # The first request for a timeframe can return stale cached bars while the
    # terminal downloads the rest in the background — retry briefly, then give up.
    for _ in range(5):
        if rates is not None and len(rates) and not _is_stale(rates, tf, tick_time):
            break
        time.sleep(1.0)
        rates = mt5.copy_rates_from_pos(mt5_sym, _TF_MAP[tf], 0, _BAR_COUNT[tf])
    if rates is None or len(rates) == 0 or _is_stale(rates, tf, tick_time):
        return None
    df = pd.DataFrame(rates)
    df["time"] = pd.to_datetime(df["time"], unit="s")
    df = df.set_index("time").rename(columns={
        "open": "Open", "high": "High", "low": "Low", "close": "Close", "tick_volume": "Volume",
    })
    return df[["Open", "High", "Low", "Close", "Volume"]]


def get_market_data(symbol: str) -> dict:
    ac = _asset_class(symbol)

    if not _ensure_init():
        return _empty(symbol, ac,
                       f"MT5 terminal not reachable ({mt5.last_error()}). "
                       "Is MetaTrader 5 running and logged in on this machine?")

    mt5_sym = _mt5_symbol(symbol)
    data: dict = {"symbol": symbol, "asset_class": ac, "sources": {}, "data_quality": "full", "data_note": ""}

    tick0 = mt5.symbol_info_tick(mt5_sym)
    tick_time = int(tick0.time) if tick0 and tick0.time else None
    utc_offset = _server_offset_hours(tick0)

    for tf in _TF_MAP:
        df = _rates_df(mt5_sym, tf, tick_time)
        if df is not None and not df.empty:
            df = _add_indicators(df)
            df.attrs["source"] = "mt5"
            df.attrs["server_utc_offset_h"] = utc_offset  # index is naive broker server time
            data[tf] = df
            data["sources"][tf] = "mt5"

    fetched = [tf for tf in _TF_MAP if tf in data]
    if not fetched:
        return _empty(symbol, ac,
                       f"No MT5 data for '{mt5_sym}' (mapped from {symbol}). "
                       "Check it's in Market Watch, or add a mapping in config.MT5_SYMBOL_MAP.")

    tick = mt5.symbol_info_tick(mt5_sym)
    price = (tick.bid + tick.ask) / 2 if tick and tick.bid and tick.ask else None
    if price is None:
        last_tf = "1d" if "1d" in data else fetched[-1]
        price = float(data[last_tf]["Close"].iloc[-1])
    data["current_price"] = _tick_round(price, ac)
    data["current_price_source"] = "mt5"
    data["divergence"] = None

    info = mt5.symbol_info(mt5_sym)
    term = mt5.terminal_info()
    data["meta"] = {
        "name":       info.description if info else mt5_sym,
        "sector":     "N/A",
        "currency":   info.currency_profit if info else "N/A",
        "market_cap": None,
        "source":     "mt5",
    }

    missing = [tf for tf in _TF_MAP if tf not in data]
    note = f"Source: MT5 ({mt5_sym} on {term.name if term else 'MT5'})."
    if missing:
        data["data_quality"] = "partial"
        note += f" Timeframes unavailable: {', '.join(missing)}."
    data["data_note"] = note
    return data


def usd_per_point(mt5_sym: str) -> float | None:
    """Account-currency P/L of 1.0 lot over a 1.0 price move, from MT5's own profit
    calculator. Some brokers report a wrong tick_value for index CFDs (Coinexx U30USD
    says $0.01/point when it is really $1), so tick_value/tick_size is only a fallback."""
    if not _ensure_init():
        return None
    tick = mt5.symbol_info_tick(mt5_sym)
    info = mt5.symbol_info(mt5_sym)
    price = (tick.bid or tick.ask) if tick else None
    if price:
        v = mt5.order_calc_profit(mt5.ORDER_TYPE_BUY, mt5_sym, 1.0, price, price + 1.0)
        if v:
            return abs(v)
    if info and info.trade_tick_size:
        return info.trade_tick_value / info.trade_tick_size
    return None
