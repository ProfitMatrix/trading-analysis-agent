from datetime import datetime
import yfinance as yf

_BULLISH = {"surge","rally","gain","rise","bull","growth","positive","beat","exceed","strong","record","soar","jump"}
_BEARISH = {"drop","fall","decline","down","bear","loss","weak","miss","cut","fear","crash","plunge","warning","risk"}


def _score_headline(title: str) -> float:
    t = title.lower()
    score = 0.5
    for w in _BULLISH:
        if w in t:
            score += 0.06
    for w in _BEARISH:
        if w in t:
            score -= 0.06
    return max(0.0, min(1.0, score))


def get_sentiment(symbol: str, yf_symbol: str) -> dict:
    # Starts as "unavailable" — yfinance .news is empty for most FX/futures/index
    # symbols, and we must NOT report a confident "Neutral" off zero headlines.
    # label/score only become real once at least one headline is actually scored.
    result = {
        "symbol":    symbol,
        "news":      [],
        "score":     None,
        "label":     None,
        "available": False,
        "data_src":  "Yahoo Finance",
    }

    try:
        ticker = yf.Ticker(yf_symbol)
        news   = ticker.news or []
        scores = []

        for item in news[:15]:
            title = item.get("title", "")
            if not title:
                continue
            s = _score_headline(title)
            scores.append(s)
            result["news"].append({
                "title":     title,
                "publisher": item.get("publisher", ""),
                "link":      item.get("link", ""),
                "time":      _fmt_ts(item.get("providerPublishTime", 0)),
                "sentiment": "Bullish" if s > 0.6 else "Bearish" if s < 0.4 else "Neutral",
            })

        if scores:
            avg = sum(scores) / len(scores)
            result["score"]     = round(avg, 2)
            result["label"]     = "Bullish" if avg > 0.6 else "Bearish" if avg < 0.4 else "Neutral"
            result["available"] = True

    except Exception as e:
        result["error"] = str(e)

    return result


def _fmt_ts(ts: int) -> str:
    try:
        return datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M")
    except Exception:
        return "N/A"
