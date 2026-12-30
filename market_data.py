import yfinance as yf
import pandas as pd
import numpy as np
from config import TIMEFRAME_CONFIG, TWELVE_DATA_KEY
import twelvedata as td


# ─── Symbol conversion ────────────────────────────────────────────────────────

_FOREX = {
    "EURUSD","GBPUSD","USDJPY","USDCHF","AUDUSD","NZDUSD","USDCAD",
    "EURGBP","EURJPY","GBPJPY","EURCAD","GBPCAD",
    "AUDCAD","EURAUD","GBPAUD","CADJPY","AUDNZD","NZDJPY",
}
_CRYPTO_BASES = {
    "BTC","ETH","SOL","ADA","XRP","DOGE","AVAX","DOT","LINK","MATIC",
    "BNB","SHIB","LTC","BCH","ALGO","ATOM","FTM","NEAR","SAND","MANA",
}
_INDICES = {
    "SPX":"^GSPC","NDX":"^NDX","DJI":"^DJI","VIX":"^VIX","RUT":"^RUT",
    "DAX":"^GDAXI","FTSE":"^FTSE","NKY":"^N225","HSI":"^HSI",
}

# TradingView CFD names → yfinance futures/index tickers
_CFD_MAP = {
    "US30":   "^DJI",     # Dow Jones
    "US500":  "^GSPC",    # S&P 500
    "NAS100": "^NDX",     # NASDAQ 100
    "UK100":  "^FTSE",    # FTSE 100
    "GER40":  "^GDAXI",   # DAX
    "JPN225": "^N225",    # Nikkei
    "AUS200": "^AXJO",    # ASX 200
    "XAUUSD": "GC=F",     # Gold futures
    "XAGUSD": "SI=F",     # Silver futures
    "USOIL":  "CL=F",     # Crude Oil WTI futures
    "USOUSD": "CL=F",     # Crude Oil (alt name)
    "UKOIL":  "BZ=F",     # Brent Crude futures
    "NGAS":   "NG=F",     # Natural Gas futures
    "COPPER": "HG=F",     # Copper futures
}

# Asset-class detection drives per-class source routing.
_METALS = {"XAUUSD", "XAGUSD"}
_INDEX_NAMES = (
    {"US30","US500","NAS100","US100","SPX500","UK100","GER40","JPN225","AUS200"}
    | set(_INDICES.keys())
)


def tv_to_yf(symbol: str) -> str:
    """Return the best single yfinance symbol (used externally for sentiment etc.)."""
    return _yf_candidates(symbol)[0]


def _yf_candidates(symbol: str) -> list[str]:
    """
    Return an ordered list of yfinance symbol formats to try.
    The first one that returns data wins.
    """
    if ":" in symbol:
        symbol = symbol.split(":", 1)[1]
    su = symbol.upper()

    if su in _CFD_MAP:
        return [_CFD_MAP[su]]

    if su in _INDICES:
        return [_INDICES[su]]

    if su in _FOREX:
        base, quote = su[:3], su[3:]
        return [
            f"{base}{quote}=X",    # standard:  EURUSD=X
            f"{base}/{quote}",     # slash form
            f"{base}-{quote}",     # dash form  (rare)
            f"{base}{quote}",      # bare       (last resort)
        ]

    for base in _CRYPTO_BASES:
        if su.startswith(base):
            bare = su.replace("USDT", "").replace("USD", "")  # USDT must come first
            return [
                f"{bare}-USD",
                f"{bare}USD=X",
                f"{bare}-USDT",
                bare,
            ]

    # Stocks / ETFs / unknown
    return [su, su + ".US", su.lower()]


# Display/snapshot precision per asset class — kills float32 artifacts like
# 30407.810546875 by rounding to the instrument's natural tick.
_TICK_DP = {"index": 2, "forex": 5, "crypto": 2, "metal": 2, "stock": 2}


def _tick_round(value, asset_class: str):
    """Round a price to its instrument tick. None-safe; NaN → None."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), _TICK_DP.get(asset_class, 2))


def _asset_class(symbol: str) -> str:
    su = symbol.upper().split(":")[-1]
    if su in _METALS:
        return "metal"
    if su in _INDEX_NAMES:
        return "index"
    if su in _FOREX:
        return "forex"
    if any(su.startswith(b) for b in _CRYPTO_BASES):
        return "crypto"
    return "stock"


# ─── Indicators (pure numpy/pandas — no pandas-ta needed) ────────────────────

def _ema(series: pd.Series, n: int) -> pd.Series:
    return series.ewm(span=n, adjust=False).mean()

def _sma(series: pd.Series, n: int) -> pd.Series:
    return series.rolling(n).mean()

def _rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0).rolling(n).mean()
    loss = (-delta.clip(upper=0)).rolling(n).mean()
    rs = gain / loss.replace(0, np.nan)
    return 100 - 100 / (1 + rs)

def _macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast = _ema(series, fast)
    ema_slow = _ema(series, slow)
    macd_line = ema_fast - ema_slow
    sig_line  = _ema(macd_line, signal)
    hist      = macd_line - sig_line
    return macd_line, sig_line, hist

def _bbands(series: pd.Series, n=20, std_mult=2):
    mid   = _sma(series, n)
    std   = series.rolling(n).std()
    upper = mid + std_mult * std
    lower = mid - std_mult * std
    return upper, mid, lower

def _atr(high: pd.Series, low: pd.Series, close: pd.Series, n: int = 14) -> pd.Series:
    h_l   = high - low
    h_pc  = (high - close.shift()).abs()
    l_pc  = (low  - close.shift()).abs()
    tr    = pd.concat([h_l, h_pc, l_pc], axis=1).max(axis=1)
    return tr.rolling(n).mean()

def _stoch(high: pd.Series, low: pd.Series, close: pd.Series, k=14, d=3):
    lowest  = low.rolling(k).min()
    highest = high.rolling(k).max()
    K = 100 * (close - lowest) / (highest - lowest).replace(0, np.nan)
    D = K.rolling(d).mean()
    return K, D

def _adx(high: pd.Series, low: pd.Series, close: pd.Series, n=14) -> pd.Series:
    up_move   = high.diff()
    down_move = -low.diff()
    plus_dm   = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
    minus_dm  = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
    tr        = _atr(high, low, close, 1)  # raw TR
    atr_n     = _atr(high, low, close, n)
    plus_di   = 100 * pd.Series(plus_dm,  index=close.index).rolling(n).mean() / atr_n
    minus_di  = 100 * pd.Series(minus_dm, index=close.index).rolling(n).mean() / atr_n
    dx        = 100 * (plus_di - minus_di).abs() / (plus_di + minus_di).replace(0, np.nan)
    return dx.rolling(n).mean()


def _add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    if len(df) < 20:
        return df
    c, h, l, v = df["Close"], df["High"], df["Low"], df["Volume"]

    df["EMA_9"]   = _ema(c, 9)
    df["EMA_21"]  = _ema(c, 21)
    df["EMA_50"]  = _ema(c, 50)
    df["EMA_200"] = _ema(c, 200)
    df["SMA_20"]  = _sma(c, 20)

    df["RSI"] = _rsi(c)

    macd_l, macd_s, macd_h = _macd(c)
    df["MACD"] = macd_l; df["MACD_sig"] = macd_s; df["MACD_hist"] = macd_h

    df["BB_upper"], df["BB_mid"], df["BB_lower"] = _bbands(c)

    df["ATR"]     = _atr(h, l, c)
    df["STOCH_k"], df["STOCH_d"] = _stoch(h, l, c)
    df["ADX"]     = _adx(h, l, c)

    df["Vol_SMA"]   = _sma(v, 20)
    df["Vol_ratio"] = v / df["Vol_SMA"].replace(0, np.nan)

    return df


# ─── Source helpers ──────────────────────────────────────────────────────────

_INTRADAY_TFS = ("1m", "5m", "15m", "1h", "4h")
_HISTORY_TFS  = ("1d", "1wk")   # long history (drives Hurst/GARCH bar counts)


def _yf_ticker(symbol: str):
    """Resolve a working yfinance ticker (tries candidate formats)."""
    for cand in _yf_candidates(symbol):
        try:
            t = yf.Ticker(cand)
            if not t.history(interval="1d", period="5d").empty:
                return t, cand
        except Exception:
            continue
    return None, None


def _yf_series(ticker, tf: str) -> pd.DataFrame | None:
    """One timeframe from yfinance, matching the original fetch/resample logic."""
    cfg = TIMEFRAME_CONFIG.get(tf)
    if ticker is None or not cfg:
        return None
    try:
        if tf == "4h":
            df = ticker.history(interval="1h", period=cfg["period"])
            if df.empty:
                return None
            df = (df.resample("4h")
                    .agg({"Open":"first","High":"max","Low":"min","Close":"last","Volume":"sum"})
                    .dropna())
        else:
            df = ticker.history(interval=cfg["interval"], period=cfg["period"])
        return df if not df.empty else None
    except Exception:
        return None


def _fetch_tf(symbol: str, tf: str, primary: str, yf_ticker) -> tuple[pd.DataFrame | None, str | None]:
    """Fetch ONE timeframe from a single source (primary, then the other). Never blends."""
    order = ("twelvedata", "yfinance") if primary == "twelvedata" else ("yfinance", "twelvedata")
    for src in order:
        if src == "twelvedata":
            df = td.fetch_series(symbol, tf, outputsize=500) if TWELVE_DATA_KEY else None
        else:
            df = _yf_series(yf_ticker, tf)
        if df is not None and not df.empty:
            return df, src
    return None, None


def _yf_last_price(ticker) -> float | None:
    if ticker is None:
        return None
    try:
        p = float(ticker.fast_info.last_price or 0)
        return p or None
    except Exception:
        return None


def _yf_meta(ticker, symbol: str) -> dict:
    if ticker is not None:
        try:
            i = ticker.info
            return {
                "name":       i.get("longName", symbol),
                "sector":     i.get("sector", "N/A"),
                "currency":   i.get("currency", "N/A"),
                "market_cap": i.get("marketCap"),
                "source":     "yfinance",
            }
        except Exception:
            pass
    return {"name": symbol, "sector": "N/A", "currency": "N/A", "market_cap": None, "source": "none"}


def _divergence(td_price: float | None, yf_price: float | None, threshold: float = 0.5) -> dict | None:
    """Cross-check the two sources' latest price; flag if they diverge beyond threshold %."""
    if td_price and yf_price:
        pct = round(abs(td_price - yf_price) / yf_price * 100, 3)
        return {
            "twelvedata": round(td_price, 5),
            "yfinance":   round(yf_price, 5),
            "pct":        pct,
            "flag":       pct > threshold,
        }
    return None


# ─── Fetch data (multi-source, traceable) ────────────────────────────────────

def get_market_data(symbol: str) -> dict:
    """
    Best source per asset class, with the OTHER as fallback. Each timeframe series
    comes from a single source (tagged in data['sources']); sources only combine
    across roles (price vs long-history vs metadata vs cross-check), never within
    one candle series.
    """
    ac = _asset_class(symbol)
    intraday_primary = "twelvedata" if ac in ("forex", "metal", "crypto") else "yfinance"
    yf_t, _ = _yf_ticker(symbol)

    data: dict = {
        "symbol": symbol, "asset_class": ac, "sources": {},
        "data_quality": "full", "data_note": "",
    }

    # Intraday → per-class primary; daily/weekly → yfinance (long history for R)
    for tf in _INTRADAY_TFS:
        df, src = _fetch_tf(symbol, tf, intraday_primary, yf_t)
        if df is not None and not df.empty:
            df = _add_indicators(df)
            df.attrs["source"] = src
            data[tf] = df
            data["sources"][tf] = src

    for tf in _HISTORY_TFS:
        df, src = _fetch_tf(symbol, tf, "yfinance", yf_t)
        if df is not None and not df.empty:
            df = _add_indicators(df)
            df.attrs["source"] = src
            data[tf] = df
            data["sources"][tf] = src

    fetched = [tf for tf in (_INTRADAY_TFS + _HISTORY_TFS) if tf in data]
    if not fetched:
        print(f"    [{symbol}] no data from Twelve Data or yfinance — chart-only analysis")
        data.update({
            "data_quality": "none",
            "data_note": "No automated data available. Analyze from chart reading and general market knowledge.",
            "current_price": None, "current_price_source": None, "divergence": None,
            "meta": {"name": symbol, "sector": "N/A", "currency": "N/A", "market_cap": None, "source": "none"},
        })
        return data

    # Cross-check prices (one TD price call; skip for indices — no TD free data)
    td_price = td.current_price(symbol) if (TWELVE_DATA_KEY and ac != "index") else None
    yf_price = _yf_last_price(yf_t)

    if ac in ("forex", "metal", "crypto") and td_price:
        data["current_price"], data["current_price_source"] = td_price, "twelvedata"
    elif yf_price:
        data["current_price"], data["current_price_source"] = yf_price, "yfinance"
    elif td_price:
        data["current_price"], data["current_price_source"] = td_price, "twelvedata"
    else:
        lc = "1d" if "1d" in data else fetched[-1]
        data["current_price"] = float(data[lc]["Close"].iloc[-1])
        data["current_price_source"] = data["sources"][lc]

    # Round to instrument tick so the displayed/snapshotted price is clean.
    data["current_price"] = _tick_round(data.get("current_price"), ac)

    data["divergence"] = _divergence(td_price, yf_price)
    data["meta"] = _yf_meta(yf_t, symbol)

    # Data-quality note with provenance
    missing = [tf for tf in (_INTRADAY_TFS + _HISTORY_TFS) if tf not in data]
    note = f"Sources: {', '.join(sorted(set(data['sources'].values())))}."
    if missing:
        data["data_quality"] = "partial"
        note += f" Timeframes unavailable: {', '.join(missing)}."
    if data["divergence"] and data["divergence"]["flag"]:
        d = data["divergence"]
        note += f" ⚠ Source divergence {d['pct']}% (TD {d['twelvedata']} vs YF {d['yfinance']})."
    data["data_note"] = note
    return data


# ─── S/R levels ──────────────────────────────────────────────────────────────

def _sr_levels(df: pd.DataFrame, n: int = 8) -> dict:
    if df is None or len(df) < n * 2 + 1:
        return {"support": [], "resistance": []}
    highs = df["High"].values
    lows  = df["Low"].values
    price = df["Close"].iloc[-1]
    sup, res = [], []
    for i in range(n, len(highs) - n):
        if lows[i]  == lows[i-n:i+n+1].min():
            sup.append(float(lows[i]))
        if highs[i] == highs[i-n:i+n+1].max():
            res.append(float(highs[i]))
    sup = sorted([s for s in sup if s < price], reverse=True)[:5]
    res = sorted([r for r in res if r > price])[:5]
    return {"support": sup, "resistance": res}


# ─── Summary dict used by the analyser ───────────────────────────────────────

def _round(v, d=4):
    return round(float(v), d) if v is not None and not (isinstance(v, float) and np.isnan(v)) else None

def build_summary(symbol: str, data: dict) -> dict:
    summary = {
        "symbol":               symbol,
        "asset_class":          data.get("asset_class"),
        "current_price":        data.get("current_price"),
        "current_price_source": data.get("current_price_source"),
        "meta":                 data.get("meta", {}),
        "data_quality":         data.get("data_quality", "full"),
        "data_note":            data.get("data_note", ""),
        "sources":              data.get("sources", {}),
        "divergence":           data.get("divergence"),
        "timeframes":           {},
    }

    for tf, df in data.items():
        if not isinstance(df, pd.DataFrame) or len(df) < 2:
            continue
        last, prev = df.iloc[-1], df.iloc[-2]

        def g(col):
            v = last.get(col)
            return None if v is None or (isinstance(v, float) and np.isnan(v)) else float(v)

        close = g("Close")
        if close is None:
            continue

        prev_close = float(prev["Close"]) if not np.isnan(prev["Close"]) else close
        chg = _round((close - prev_close) / prev_close * 100, 2) if prev_close else None

        tf_d: dict = {
            "close":      _round(close),
            "change_pct": chg,
            "source":     data.get("sources", {}).get(tf) or df.attrs.get("source"),
        }

        rsi = g("RSI")
        if rsi is not None:
            tf_d["rsi"] = _round(rsi, 1)
            tf_d["rsi_signal"] = "Overbought" if rsi > 70 else "Oversold" if rsi < 30 else "Neutral"

        macd_h = g("MACD_hist")
        if macd_h is not None:
            tf_d["macd"]        = _round(g("MACD"), 6)
            tf_d["macd_sig"]    = _round(g("MACD_sig"), 6)
            tf_d["macd_hist"]   = _round(macd_h, 6)
            tf_d["macd_signal"] = "Bullish" if macd_h > 0 else "Bearish"

        e9, e21, e50, e200 = g("EMA_9"), g("EMA_21"), g("EMA_50"), g("EMA_200")
        if all(v is not None for v in [e9, e21, e50, e200]):
            tf_d.update({"ema_9":_round(e9),"ema_21":_round(e21),"ema_50":_round(e50),"ema_200":_round(e200)})
            if close > e9 > e21 > e50 > e200:
                tf_d["ema_trend"] = "Strong Uptrend"
            elif close < e9 < e21 < e50 < e200:
                tf_d["ema_trend"] = "Strong Downtrend"
            elif close > e50:
                tf_d["ema_trend"] = "Above 50 EMA"
            else:
                tf_d["ema_trend"] = "Below 50 EMA"

        bbu, bbm, bbl = g("BB_upper"), g("BB_mid"), g("BB_lower")
        if all(v is not None for v in [bbu, bbm, bbl]) and bbu != bbl:
            pos = (close - bbl) / (bbu - bbl)
            tf_d.update({"bb_upper":_round(bbu),"bb_mid":_round(bbm),"bb_lower":_round(bbl),"bb_pos":_round(pos*100,1)})
            tf_d["bb_signal"] = "Near Upper" if pos > 0.8 else "Near Lower" if pos < 0.2 else "Mid-Range"

        atr = g("ATR")
        if atr is not None:
            tf_d["atr"]     = _round(atr)
            tf_d["atr_pct"] = _round(atr / close * 100, 2)

        adx = g("ADX")
        if adx is not None:
            tf_d["adx"]            = _round(adx, 1)
            tf_d["trend_strength"] = "Strong (Trending)" if adx > 25 else "Weak (Ranging)"

        sk, sd = g("STOCH_k"), g("STOCH_d")
        if sk is not None:
            tf_d["stoch_k"] = _round(sk, 1)
            tf_d["stoch_d"] = _round(sd, 1) if sd is not None else None
            tf_d["stoch_signal"] = "Overbought" if sk > 80 else "Oversold" if sk < 20 else "Neutral"

        vr = g("Vol_ratio")
        if vr is not None:
            tf_d["volume_ratio"]  = _round(vr, 2)
            tf_d["volume_signal"] = "High Volume" if vr > 1.5 else "Low Volume" if vr < 0.5 else "Normal"

        sr = _sr_levels(df)
        tf_d["support"]    = [_round(s) for s in sr["support"]]
        tf_d["resistance"] = [_round(r) for r in sr["resistance"]]

        summary["timeframes"][tf] = tf_d

    return summary
