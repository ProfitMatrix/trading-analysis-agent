"""
Twelve Data price source — replaces the yfinance/browser path for cleaner,
official OHLCV on forex, indices and commodities. Returns pandas DataFrames in
the SAME shape yfinance produced (Open/High/Low/Close/Volume + DatetimeIndex),
so the rest of the pipeline (indicators, R stats, charts) is unchanged.

Free tier = 8 requests/min, 800/day — a simple rate-limit guard is built in.
"""
import time
import requests
import pandas as pd
from config import TWELVE_DATA_KEY

TD_BASE = "https://api.twelvedata.com"

# TradingView/CFD names → Twelve Data symbols.
_INDEX = {
    "NAS100": "NDX", "US100": "NDX", "USTEC": "NDX",
    "US30": "DJI", "US500": "SPX", "SPX500": "SPX", "US500CASH": "SPX",
    "GER40": "DAX", "UK100": "FTSE", "JPN225": "N225",
}
_COMMODITY = {"USOIL": "WTI/USD", "UKOIL": "BRENT/USD", "NGAS": "NG/USD"}

_TF = {"1m": "1min", "5m": "5min", "15m": "15min", "1h": "1h", "4h": "4h", "1d": "1day", "1wk": "1week"}


def to_td_symbol(symbol: str) -> str:
    if ":" in symbol:
        symbol = symbol.split(":", 1)[1]
    su = symbol.upper()
    if su in _INDEX:
        return _INDEX[su]
    if su in _COMMODITY:
        return _COMMODITY[su]
    # 6-char pairs → forex/metal slash form (covers EURUSD, XAUUSD, XAGUSD, BTCUSD…)
    if len(su) == 6 and su.isalpha():
        return f"{su[:3]}/{su[3:]}"
    return su  # stock / already-formatted


# ── Rate-limit guard: keep under 8 requests / 60s ─────────────────────────────
_calls: list[float] = []

def _throttle(limit: int = 8, window: float = 60.0):
    now = time.time()
    _calls[:] = [t for t in _calls if now - t < window]
    if len(_calls) >= limit:
        time.sleep(window - (now - _calls[0]) + 0.2)
    _calls.append(time.time())


def fetch_series(symbol: str, tf: str, outputsize: int = 500) -> pd.DataFrame | None:
    interval = _TF.get(tf)
    if not interval or not TWELVE_DATA_KEY:
        return None
    _throttle()
    try:
        r = requests.get(f"{TD_BASE}/time_series", params={
            "symbol": to_td_symbol(symbol),
            "interval": interval,
            "outputsize": outputsize,
            "order": "ASC",
            "timezone": "UTC",   # force UTC candle timestamps (TD defaults to exchange-local for FX/metals)
            "apikey": TWELVE_DATA_KEY,
        }, timeout=15)
        j = r.json()
    except Exception:
        return None

    if not isinstance(j, dict) or j.get("status") == "error" or "values" not in j:
        return None

    df = pd.DataFrame(j["values"])
    if df.empty:
        return None
    df["datetime"] = pd.to_datetime(df["datetime"])
    df = df.set_index("datetime").sort_index()
    for col in ("open", "high", "low", "close"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "volume" in df.columns:
        df["volume"] = pd.to_numeric(df["volume"], errors="coerce").fillna(0)
    else:
        df["volume"] = 0.0  # forex / indices have no volume on Twelve Data
    df = df.rename(columns={"open": "Open", "high": "High", "low": "Low", "close": "Close", "volume": "Volume"})
    return df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Open", "High", "Low", "Close"])


def current_price(symbol: str) -> float | None:
    if not TWELVE_DATA_KEY:
        return None
    _throttle()
    try:
        r = requests.get(f"{TD_BASE}/price", params={"symbol": to_td_symbol(symbol), "apikey": TWELVE_DATA_KEY}, timeout=10)
        j = r.json()
        return float(j["price"]) if isinstance(j, dict) and j.get("price") else None
    except Exception:
        return None
