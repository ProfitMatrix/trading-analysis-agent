"""Step 3a: deterministic (no-model) tagging of every signal group from its text.

Fills: pair, direction, entry, stop, targets, session, timeframe (if stated in text),
outcome / result_pips / r_multiple (from follow-ups only), news_context.
Setup/concept/evidence default to unclear/[]/text-only; kb/vision_tag.py overrides them for
groups with charts. kb/build_tagged.py merges both into kb/signals_tagged.jsonl.
"""
import json, re
from datetime import datetime
from zoneinfo import ZoneInfo
from pathlib import Path

KB = Path(__file__).resolve().parent
NY = ZoneInfo("America/New_York")

NUM = r"(\d{1,6}(?:[.,]\d+)?)"
ENTRY_RES = [
    re.compile(rf"\bentry\s*(?:price)?\s*[:@=]?\s*(?:@\s*)?{NUM}", re.I),
    re.compile(rf"\b(?:buy|sell)(?:ing)?\s*(?:stop|limit)?\s*(?:now)?\s*(?:@|at|from|around)\s*{NUM}", re.I),
    re.compile(rf"\b(?:buy|sell)\s+(?:stop\s+|limit\s+)?{NUM}", re.I),
    re.compile(rf"\b[A-Z]{{6}}(?:\.pro)?\s+(?:buy|sell)\s+{NUM}", re.I),
    re.compile(rf"\b(?:buy|sell)(?:ing|s)?\s+(?!to\b)[a-z0-9.]{{2,8}}\s+(?:@\s*|at\s+)?{NUM}", re.I),   # "Buying nas 14080.85"
]
STOP_RE = re.compile(rf"(?<!buy )(?<!sell )\b(?:sl|stop\s*loss|stop)\s*(?:@|:|=|at|💰)?\s*{NUM}", re.I)
TP_RE = re.compile(
    rf"\b(?:tp\s*\d?|take\s*profit\s*\d?|target\s*\d?)\s*(?::|@|=|💰|at)\s*{NUM}(?![\d.,])(?!\s*\+?\s*pips?)"  # TP1: 1.2 / TP @1980 (not "tp at 200 pips")
    rf"|\b(?:\d\s*tp|tp\s*\d?|take\s*profit\s*\d?|target\s*\d?)\s+{NUM}(?![\d.,])(?!\s*\+?\s*pips?)",  # TP2 1.2 / 1TP 1777 / Target 1800
    re.I)
TO_TARGET_RE = re.compile(rf"\b(?:buy|sell|buying|selling)\b[^\n]*?\bto\s+\$?{NUM}", re.I)
TF_RE = re.compile(r"\b(1|5|15|30)\s*(?:m|min|mins|minute)\b|\bm(1|5|15|30)\b|\b(1|4)\s*(?:h|hr|hour)\b|\bh(1|4)\b|\b(daily|d1)\b", re.I)
NEWS_RE = re.compile(r"\b(news|cpi|ppi|nfp|non[- ]?farm|fomc|fed|powell|rate decision|interest rates?|gdp|jobless|unemployment|pmi|retail sales|earnings|tariffs?)\b", re.I)

PIPS_RE = re.compile(r"(?<![-\d])\+?\s*(\d{1,5})\s*\+?\s*pips?\b|(?<![\w-])\+\s*(\d{1,5})\b", re.I)
TALLY_RE = re.compile(r"\b(this|last|the)\s+(week|month|day|year)\b|\btoday\b|\bweekly\b|\bmonthly\b|\bin the last\b|\bthis room\b", re.I)
NEG_PIPS_RE =re.compile(r"-\s*(\d{1,5})\s*pips?\b", re.I)
TP_HIT_RES = [
    (3, re.compile(r"\b(tp\s*3|3rd tp|third tp|tp three)\b.*?(hit|✅|done|smashed)|\b(hit|full)\s*tp\s*3\b|\btp\s*3\s*✅", re.I)),
    (2, re.compile(r"\b(tp\s*2|2nd tp|second tp|tp two)\b.*?(hit|✅|done|smashed)|\bhit\s*tp\s*2\b|\btp\s*2\s*✅|\+.*\btp\s*2\b", re.I)),
    (1, re.compile(r"^\s*tp\s*1\b|\b(tp\s*1|1st tp|first tp|tp one)\b.*?(hit|✅|done)|\bhit\s*tp\s*1?\b|\btp\s*1?\s*(hit|✅)|^\s*tp\s*!*\s*$|\+.*\btp\s*1\b|\bfull tp\b|\btp fully hit\b", re.I)),
]
SL_RE = re.compile(r"\b(stopped\s*(out|our)?|sl\s*(hit|got hit|taken)|hit\s*(my\s*|our\s*)?(sl|risk)|took\s*(the\s*)?(sl|loss)|stop\s*loss\s*hit|stops\s*hit)\b", re.I)
BE_RE = re.compile(r"^\s*(be|break\s*even|breakeven)\s*[.!]*\s*$|\b(closed?|stopped|out)\s*(\w+\s+)?(at\s*)?(be|break\s*even|breakeven)\b|\b(be|breakeven)\s*hit\b", re.I)
CLOSE_LOSS_RE = re.compile(r"\b(closed?|cut)\b.*\b(loss|small loss|red)\b|\bsmall loss(es)?\b", re.I)
CLOSE_PROFIT_RE = re.compile(r"\b(close|closed|closing|secure|secured)\b.*\b(profit|profits|pips?|\+)", re.I)


def session_of(dt_iso):
    h = datetime.fromisoformat(dt_iso).astimezone(NY).hour
    if h >= 19 or h < 3:
        return "asia"
    if h < 8:
        return "london"
    if h < 17:
        return "ny"
    return "unknown"


def fnum(s):
    try:
        return float(s.replace(",", "."))
    except ValueError:
        return None


def plausible(raw, ref):
    """raw = matched string. Bare small integers are usually 'tp 1', 'sell 30' or pip counts, not prices."""
    x = fnum(raw) if isinstance(raw, str) else raw
    if x is None or x <= 0:
        return False
    if ref:
        return abs(x - ref) / ref < 0.15
    return isinstance(raw, str) and (("." in raw or "," in raw) or x >= 100)


def levels(group):
    call_txt = group["messages"][0]["text"]
    texts = [m["text"] for m in group["messages"] if m["role"] in ("call", "followup")]
    entry = None
    for rx in ENTRY_RES:
        m = rx.search(call_txt)
        if m and plausible(m.group(1), None):
            entry = fnum(m.group(1))
            break
    stop, targets = None, []
    # "Buy gold 4062 to 4150" / "looking to buy to 4200": the number after "to" is a target
    for m in TO_TARGET_RE.finditer(call_txt):
        if plausible(m.group(1), entry):
            targets.append(fnum(m.group(1)))
    for t in texts:
        if PIPS_RE.search(t) and not TP_RE.search(t) and not STOP_RE.search(t):
            continue
        if stop is None:
            m = STOP_RE.search(t)
            if m and plausible(m.group(1), entry):
                stop = fnum(m.group(1))
        for m in TP_RE.finditer(t):
            raw = m.group(1) or m.group(2)
            if plausible(raw, entry or stop) and fnum(raw) not in targets:
                targets.append(fnum(raw))
    return entry, stop, targets


def timeframe_from_text(text):
    m = TF_RE.search(text)
    if not m:
        return "unknown"
    g = [x for x in m.groups() if x]
    v = g[0].lower()
    if v in ("daily", "d1"):
        return "D"
    if "h" in m.group(0).lower():
        return {"1": "1h", "4": "4h"}[v]
    return {"1": "1m", "5": "5m", "15": "15m", "30": "30m"}.get(v, "unknown")


def outcome_of(group):
    """Outcome only from follow-up messages (never the call itself). Returns outcome, pips, flags, evidence ids."""
    hits, flags = [], []
    pips_seen, neg_pips = [], []
    for m in group["messages"]:
        if m["role"] == "call":
            continue
        t = m["text"]
        if not t.strip():
            continue
        for lvl, rx in TP_HIT_RES:
            if rx.search(t):
                hits.append((f"tp{lvl}", m["id"]))
                break
        else:
            if SL_RE.search(t):
                hits.append(("sl", m["id"]))
            elif BE_RE.search(t):
                hits.append(("be", m["id"]))
            elif CLOSE_LOSS_RE.search(t):
                hits.append(("closed_loss", m["id"]))
            elif CLOSE_PROFIT_RE.search(t):
                hits.append(("closed_profit", m["id"]))
        if TALLY_RE.search(t):      # "+2,630 pips last week", "1600 pips this week": running tallies, not this trade
            continue
        for a, b in PIPS_RE.findall(t):
            v = int(a or b)
            if 0 < v <= 5000:
                pips_seen.append(v)
        neg_pips += [int(x) for x in NEG_PIPS_RE.findall(t)]
    kinds = {h for h, _ in hits}
    tp_levels = sorted(k for k in kinds if k.startswith("tp"))
    win = bool(tp_levels or "closed_profit" in kinds or pips_seen)
    loss = bool("sl" in kinds or "closed_loss" in kinds or neg_pips)
    if win and loss:
        flags.append("conflicting_outcome")
    if tp_levels:
        outcome = tp_levels[-1]
    elif "sl" in kinds and not win:
        outcome = "sl"
    elif "closed_loss" in kinds and not win:
        outcome = "closed_loss"
    elif neg_pips and not win:
        outcome = "closed_loss"
    elif "be" in kinds and not win and not loss:
        outcome = "be"
    elif "closed_profit" in kinds or pips_seen:
        outcome = "closed_profit"
    elif win and loss:
        outcome = "unknown"
    else:
        outcome = "unknown"
    if win and loss and not tp_levels:
        # last explicit result wins, flagged
        last = hits[-1][0] if hits else "unknown"
        outcome = last
    result_pips = max(pips_seen) if pips_seen and outcome not in ("sl", "closed_loss") else (
        -max(neg_pips) if neg_pips and outcome in ("sl", "closed_loss") else None)
    if len(set(pips_seen)) > 3:
        flags.append("many_pip_reports")
    return outcome, result_pips, flags


def r_multiple(direction, entry, stop, targets, outcome):
    if not (entry and stop) or entry == stop or direction not in ("buy", "sell"):
        return None
    risk = abs(entry - stop)
    if (direction == "buy" and stop > entry) or (direction == "sell" and stop < entry):
        return None   # stop on wrong side -> bad parse
    if outcome == "sl":
        return -1.0
    if outcome == "be":
        return 0.0
    if outcome.startswith("tp"):
        i = int(outcome[2]) - 1
        if i < len(targets):
            return round(abs(targets[i] - entry) / risk, 2)
    return None


def base_record(g):
    texts = [m["text"] for m in g["messages"] if m["text"]]
    alltext = "\n".join(texts)
    entry, stop, targets = levels(g)
    outcome, pips, oflags = outcome_of(g)
    news = sorted({w.lower() for w in NEWS_RE.findall(alltext)})
    return {
        "signal_id": g["group_id"],
        "source": "flipking",
        "datetime": g["datetime"],
        "pair": g["pair"],
        "direction": g["direction"],
        "entry": entry, "stop": stop, "targets": targets,
        "timeframe": timeframe_from_text(alltext),
        "session": session_of(g["datetime"]),
        "setup_type": "unclear",
        "concept": [],
        "outcome": outcome,
        "result_pips": pips,
        "r_multiple": r_multiple(g["direction"], entry, stop, targets, outcome),
        "news_context": ", ".join(news) if news else None,
        "message_ids": g["message_ids"],
        "photos": g["photos"],
        "tv_links": g["tv_links"],
        "text": alltext,
        "evidence": "text only, no chart read",
        "confidence": 1,
        "tagged_by": "rules",
        "flags": g["flags"] + oflags,
    }


def main():
    out = [base_record(json.loads(l)) for l in open(KB / "signal_groups.jsonl", encoding="utf-8")]
    with open(KB / "rules_tagged.jsonl", "w", encoding="utf-8") as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("rules-tagged", len(out))


if __name__ == "__main__":
    main()
