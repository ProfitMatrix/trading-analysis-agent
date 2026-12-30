"""
Finnhub + Alpha Vantage enrichment layer.

Finnhub  (60 req/min free):  news, analyst recs, earnings, insider & social sentiment, economic calendar
Alpha Vantage (25 req/day):  sector performance, pre-scored news sentiment (1 call covers all tickers)
"""

import requests
import time
from datetime import datetime, timedelta
from config import FINNHUB_KEY, ALPHA_VANTAGE_KEY

FH_BASE  = "https://finnhub.io/api/v1"
AV_BASE  = "https://www.alphavantage.co/query"

_FOREX = {
    "EURUSD","GBPUSD","USDJPY","USDCHF","AUDUSD","NZDUSD","USDCAD",
    "EURGBP","EURJPY","GBPJPY","XAUUSD","XAGUSD","EURCAD","GBPCAD",
    "AUDCAD","EURAUD","GBPAUD","CADJPY","AUDNZD","NZDJPY",
}
_CRYPTO_BASES = {
    "BTC","ETH","SOL","ADA","XRP","DOGE","AVAX","DOT","LINK","MATIC",
    "BNB","SHIB","LTC","BCH","ALGO","ATOM","FTM","NEAR",
}

def _is_stock(sym):  return sym.upper() not in _FOREX and not any(sym.upper().startswith(b) for b in _CRYPTO_BASES)
def _is_forex(sym):  return sym.upper() in _FOREX
def _is_crypto(sym): return any(sym.upper().startswith(b) for b in _CRYPTO_BASES)


# ── HTTP helpers ─────────────────────────────────────────────────────────────

def _fh(endpoint: str, params: dict) -> dict | list:
    params["token"] = FINNHUB_KEY
    try:
        r = requests.get(f"{FH_BASE}{endpoint}", params=params, timeout=10)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}

def _av(params: dict) -> dict:
    params["apikey"] = ALPHA_VANTAGE_KEY
    try:
        r = requests.get(AV_BASE, params=params, timeout=15)
        return r.json() if r.status_code == 200 else {}
    except Exception:
        return {}


# ── Sentiment helper ─────────────────────────────────────────────────────────

_BULL = {"surge","rally","gain","rise","bull","growth","beat","exceed","strong","record","soar","jump","upgrade","positive"}
_BEAR = {"drop","fall","decline","down","bear","loss","weak","miss","cut","fear","crash","plunge","downgrade","negative","warning"}

def _headline_sentiment(text: str) -> str:
    t = text.lower()
    b = sum(1 for w in _BULL if w in t)
    s = sum(1 for w in _BEAR if w in t)
    return "Bullish" if b > s else "Bearish" if s > b else "Neutral"


# ── Per-symbol enrichment ────────────────────────────────────────────────────

def enrich_symbol(symbol: str) -> dict:
    sym  = symbol.upper()
    today     = datetime.now().strftime("%Y-%m-%d")
    month_ago = (datetime.now() - timedelta(days=30)).strftime("%Y-%m-%d")
    week_out  = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")

    out = {
        "symbol":           sym,
        "news":             [],
        "recommendation":   None,   # analyst consensus
        "earnings_date":    None,   # next earnings
        "insider_signal":   None,   # insider buy/sell pressure
        "social":           None,   # Reddit/Twitter mentions
        "av_sentiment":     None,   # Alpha Vantage pre-scored news
    }

    if _is_stock(sym):
        # Finnhub company news
        news = _fh("/company-news", {"symbol": sym, "from": month_ago, "to": today})
        if isinstance(news, list):
            out["news"] = [
                {"headline": n.get("headline",""), "sentiment": _headline_sentiment(n.get("headline",""))}
                for n in news[:6]
            ]
        time.sleep(0.4)

        # Analyst recommendation trend
        rec = _fh("/stock/recommendation", {"symbol": sym})
        if isinstance(rec, list) and rec:
            r = rec[0]
            total = sum([r.get("strongBuy",0), r.get("buy",0), r.get("hold",0), r.get("sell",0), r.get("strongSell",0)])
            if total > 0:
                bull_pct = round((r.get("strongBuy",0) + r.get("buy",0)) / total * 100)
                bear_pct = round((r.get("sell",0) + r.get("strongSell",0)) / total * 100)
                out["recommendation"] = {
                    "strong_buy":  r.get("strongBuy", 0),
                    "buy":         r.get("buy", 0),
                    "hold":        r.get("hold", 0),
                    "sell":        r.get("sell", 0),
                    "strong_sell": r.get("strongSell", 0),
                    "bull_pct":    bull_pct,
                    "bear_pct":    bear_pct,
                    "consensus":   "Buy" if bull_pct > 50 else "Sell" if bear_pct > 40 else "Hold",
                }
        time.sleep(0.4)

        # Next earnings date
        cal = _fh("/stock/earnings-calendar", {"symbol": sym, "from": today, "to": week_out})
        if isinstance(cal, dict) and cal.get("earningsCalendar"):
            out["earnings_date"] = cal["earningsCalendar"][0].get("date")
        time.sleep(0.4)

        # Insider sentiment (buy/sell pressure score)
        insider = _fh("/stock/insider-sentiment", {"symbol": sym, "from": month_ago, "to": today})
        if isinstance(insider, dict) and insider.get("data"):
            last = insider["data"][-1]
            out["insider_signal"] = {
                "change":  last.get("change", 0),
                "mspr":    round(last.get("mspr", 0), 4),  # Monthly Share Purchase Ratio
                "signal":  "Buying" if last.get("change", 0) > 0 else "Selling",
            }
        time.sleep(0.4)

        # Social sentiment (Reddit/Twitter)
        social = _fh("/stock/social-sentiment", {"symbol": sym, "from": month_ago})
        if isinstance(social, dict) and social.get("reddit"):
            reddit = social["reddit"][-7:] if len(social.get("reddit",[])) >= 7 else social.get("reddit",[])
            if reddit:
                mentions = sum(d.get("mention",0) for d in reddit)
                pos      = sum(d.get("positiveMention",0) for d in reddit)
                neg      = sum(d.get("negativeMention",0) for d in reddit)
                out["social"] = {
                    "mentions_7d": mentions,
                    "positive":    pos,
                    "negative":    neg,
                    "score":       round(pos / mentions * 100, 1) if mentions else 0,
                    "signal":      "Bullish" if pos > neg else "Bearish" if neg > pos else "Neutral",
                }
        time.sleep(0.4)

    elif _is_forex(sym):
        news = _fh("/news", {"category": "forex"})
        if isinstance(news, list):
            out["news"] = [
                {"headline": n.get("headline",""), "sentiment": _headline_sentiment(n.get("headline",""))}
                for n in news[:6]
            ]
        time.sleep(0.3)

    elif _is_crypto(sym):
        news = _fh("/news", {"category": "crypto"})
        if isinstance(news, list):
            out["news"] = [
                {"headline": n.get("headline",""), "sentiment": _headline_sentiment(n.get("headline",""))}
                for n in news[:6]
            ]
        time.sleep(0.3)

    return out


# ── Alpha Vantage: one call covers all stock tickers ─────────────────────────

def get_av_news_sentiment(symbols: list[str]) -> dict:
    """
    Alpha Vantage NEWS_SENTIMENT — pre-scored per article per ticker.
    One API call handles all tickers. Returns {symbol: {score, label, articles}}.
    """
    stocks = [s for s in symbols if _is_stock(s.upper())]
    if not stocks:
        return {}

    tickers = "&".join(stocks[:10])  # AV handles up to ~10 tickers cleanly
    data = _av({
        "function":    "NEWS_SENTIMENT",
        "tickers":     tickers,
        "limit":       50,
        "sort":        "LATEST",
    })

    result = {}
    feed = data.get("feed", [])
    for sym in stocks:
        articles = []
        scores   = []
        for article in feed:
            for ts in article.get("ticker_sentiment", []):
                if ts.get("ticker","").upper() == sym.upper():
                    score = float(ts.get("ticker_sentiment_score", 0))
                    label = ts.get("ticker_sentiment_label", "Neutral")
                    articles.append({
                        "title":     article.get("title",""),
                        "source":    article.get("source",""),
                        "sentiment": label,
                        "score":     round(score, 3),
                        "time":      article.get("time_published","")[:16],
                    })
                    scores.append(score)

        if scores:
            avg = sum(scores) / len(scores)
            result[sym] = {
                "avg_score": round(avg, 3),
                "label":     "Bullish" if avg > 0.15 else "Bearish" if avg < -0.15 else "Neutral",
                "articles":  articles[:5],
            }

    return result


# ── Alpha Vantage: sector performance ────────────────────────────────────────

def get_sector_performance() -> dict:
    data = _av({"function": "SECTOR"})
    realtime = data.get("Rank A: Real-Time Performance", {})
    daily    = data.get("Rank B: 1 Day Performance", {})
    weekly   = data.get("Rank C: 5 Day Performance", {})

    if not realtime:
        return {}

    sectors = {}
    for sector, perf in realtime.items():
        if sector == "Meta Data":
            continue
        sectors[sector] = {
            "realtime": perf,
            "1d":       daily.get(sector, "N/A"),
            "5d":       weekly.get(sector, "N/A"),
        }
    return sectors


# ── Finnhub: economic calendar ───────────────────────────────────────────────

def get_economic_calendar() -> list:
    today    = datetime.now().strftime("%Y-%m-%d")
    week_out = (datetime.now() + timedelta(days=7)).strftime("%Y-%m-%d")
    cal      = _fh("/calendar/economic", {"from": today, "to": week_out})
    events   = cal.get("economicCalendar", []) if isinstance(cal, dict) else []
    return [
        {
            "event":    e.get("event",""),
            "country":  e.get("country",""),
            "impact":   e.get("impact",""),
            "date":     e.get("time","")[:16],
            "estimate": e.get("estimate"),
            "previous": e.get("prev"),
        }
        for e in events
        if e.get("impact") in ["high", "medium"]
    ][:15]


# ── Main entry point ─────────────────────────────────────────────────────────

def fetch_all_external_data(symbols: list[str]) -> dict:
    """
    Fetch all external data for the pipeline.
    Returns a dict with per-symbol enrichment + market-wide context.
    """
    print("  Fetching Finnhub data per symbol...")
    per_symbol = {}
    for i, sym in enumerate(symbols, 1):
        print(f"    [{i}/{len(symbols)}] {sym}", end=" ", flush=True)
        per_symbol[sym] = enrich_symbol(sym)
        print("done")

    print("  Fetching Alpha Vantage news sentiment...")
    av_sentiment = get_av_news_sentiment(symbols)
    for sym, data in av_sentiment.items():
        if sym in per_symbol:
            per_symbol[sym]["av_sentiment"] = data

    print("  Fetching sector performance...")
    sectors = get_sector_performance()

    print("  Fetching economic calendar...")
    econ_calendar = get_economic_calendar()

    print("  Fetching Finnhub market news...")
    market_news_raw = _fh("/news", {"category": "general"})
    market_news = [n.get("headline","") for n in (market_news_raw if isinstance(market_news_raw, list) else [])[:10]]

    return {
        "per_symbol":      per_symbol,
        "sectors":         sectors,
        "econ_calendar":   econ_calendar,
        "market_news":     market_news,
    }
