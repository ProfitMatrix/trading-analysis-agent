"""Step 2: group Flip King channel messages into one record per trade idea.

Inputs : signals.jsonl (parse_tg.py), telegram/result.json (for exact unix times), kb/taxonomy.yaml
Outputs: kb/signal_groups.jsonl, kb/unassigned.jsonl

Linking order for follow-ups: reply chain -> same pair within 48h -> pair-less result
message ("tp hit", "+80 pips", "close", "running") shortly after a call.
Photos: attached to their own message; a photo-only message just before/after a call joins it.
"""
import json, re, yaml
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KB = ROOT / "kb"
CHI = ZoneInfo("America/Chicago")

PAIR_WINDOW = timedelta(hours=48)       # same-pair follow-up window
RESULT_WINDOW = timedelta(hours=12)     # pair-less result message -> latest call
PHOTO_BEFORE = timedelta(minutes=10)    # lone photo right before a call
PHOTO_AFTER = timedelta(minutes=30)     # lone photo right after a call/follow-up

tax = yaml.safe_load(open(KB / "taxonomy.yaml", encoding="utf-8"))
ALIAS = {a.lower(): p for p, al in tax["pair_aliases"].items() for a in al}
ALIAS_RE = re.compile(r"(?<![a-z0-9])(" + "|".join(sorted(map(re.escape, ALIAS), key=len, reverse=True)) + r")(?![a-z0-9])")
FX_RE = re.compile(r"\b((?:EUR|USD|GBP|JPY|AUD|NZD|CAD|CHF|XAU|XAG|BTC|ETH)(?:EUR|USD|GBP|JPY|AUD|NZD|CAD|CHF))(?:\.pro)?\b", re.I)
US30_RE = re.compile(r"\b(?:buy|sell|buying|selling|long|short)s?\s*(?:on\s+)?30\b|\b30\s+(?:buys?|sells?|longs?|shorts?)\b", re.I)

DIR_BUY = re.compile(r"\b(buy|buys|buying|bought|long|longs|longing|bullish)\b", re.I)
DIR_SELL = re.compile(r"\b(sell|sells|selling|sold|short|shorts|shorting|bearish)\b", re.I)
NUM_LEVELS = re.compile(r"\b(sl|tp\d?|stop(?:\s*loss)?|entry|@)\s*[:@💰]*\s*\d", re.I)
RESULT_RE = re.compile(
    r"(\btp\s*\d?\b|\bhit tp|\bsl\b|\bstop(ped)?\s*(out|our)\b|\bstopped\b|\bbe\b|break\s*even|breakeven|"
    r"\bclosed?\b|\bclosing\b|\bsecured?\b|\brunning\b|\bin profits?\b|\bstill in\b|\bwe up\b|\bexit(ed)?\b|"
    r"\btapped\b|\bpartials?\b|\b(another|placing|added|adding)\b.*\bentry\b|[+]\s*\d+|\b\d+\s*\+?\s*pips?\b|\bpips? (up|down)\b|\bin the blues?\b|✅)", re.I)
CRYPTO_RE = re.compile(r"\b([A-Z]{2,6}(?:BTC|USDT))\b")
FOLLOW_WORDS = re.compile(r"\b(still|hold|holding|running|close|closed|closing|secure|stops?|be|tp|pips?)\b", re.I)
NEW_CALL_WORDS = re.compile(r"\b(again|another|re-?enter|re-?entry|new|now)\b", re.I)
TV_RE = re.compile(r"https?://(?:www\.)?tradingview\.com/x/\S+")


CCY = "eur|usd|gbp|jpy|aud|nzd|cad|chf|xau|xag"
SPACED_RE = re.compile(rf"\b({CCY})[ /]({CCY})\b", re.I)


def pairs_in(text):
    text = SPACED_RE.sub(lambda m: m.group(1) + m.group(2), text)   # "aud usd", "EUR/USD"
    t = text.lower()
    found = [ALIAS[m] for m in ALIAS_RE.findall(t)]
    found += [m.upper() for m in FX_RE.findall(text)]
    if US30_RE.search(text):
        found.append("US30")
    found += [m for m in CRYPTO_RE.findall(text) if m not in ("BTCUSDT",)]
    out = []
    for p in found:
        if p not in out:
            out.append(p)
    return out


def direction_of(text):
    b, s = bool(DIR_BUY.search(text)), bool(DIR_SELL.search(text))
    return "buy" if b and not s else "sell" if s and not b else ("mixed" if b and s else None)


def load():
    raw = json.load(open(ROOT / "telegram" / "result.json", encoding="utf-8"))
    unix = {m["id"]: int(m["date_unixtime"]) for m in raw["messages"]}
    rows = [json.loads(l) for l in open(ROOT / "signals.jsonl", encoding="utf-8")]
    for r in rows:
        r["ts"] = datetime.fromtimestamp(unix[r["id"]], timezone.utc)
        r["datetime"] = r["ts"].astimezone(CHI).isoformat()
        r["text"] = r["text"] or ""
        r["tv_links"] = TV_RE.findall(r["text"])
        body = TV_RE.sub("", r["text"]).strip()
        r["pairs"] = pairs_in(body)
        r["dir"] = direction_of(body)
        r["has_levels"] = bool(NUM_LEVELS.search(body))
        r["is_result"] = bool(RESULT_RE.search(body))
        r["is_chart"] = bool(r["photo"] or r["tv_links"])
        r["bare_media"] = r["is_chart"] and not body
    rows.sort(key=lambda r: (r["ts"], r["id"]))
    return rows


def is_call(r):
    body = TV_RE.sub("", r["text"])
    if r["has_levels"] and (r["pairs"] or r["dir"] or len(NUM_LEVELS.findall(body)) >= 2):
        return "levels"
    if r["pairs"] and r["dir"] in ("buy", "sell"):
        # "still holding gold buys", "close gold buys" are follow-ups unless clearly a fresh entry
        if FOLLOW_WORDS.search(body) and not NEW_CALL_WORDS.search(body) and len(body.split()) > 2:
            return None
        return "pair+direction"
    if r["is_chart"] and r["pairs"] and not r["is_result"]:
        return "chart+pair"
    if r["is_chart"] and r["dir"] in ("buy", "sell") and not r["is_result"]:
        return "chart+direction"
    return None


def main():
    rows = load()
    groups, by_id, unassigned = [], {}, []
    msg_group = {}   # message id -> group index

    def new_group(r, reason):
        g = {"group_id": f"fk_{r['id']}", "start_id": r["id"], "datetime": r["datetime"],
             "pair": r["pairs"][0] if r["pairs"] else None,
             "pairs_mentioned": list(r["pairs"]), "direction": r["dir"] if r["dir"] in ("buy", "sell") else None,
             "start_reason": reason, "messages": [], "message_ids": [], "photos": [], "tv_links": [],
             "flags": [], "_ts": r["ts"], "_last_ts": r["ts"]}
        groups.append(g)
        attach(len(groups) - 1, r, "call", reason)
        return len(groups) - 1

    def attach(gi, r, role, how):
        g = groups[gi]
        g["messages"].append({"id": r["id"], "datetime": r["datetime"], "text": r["text"],
                              "photo": r["photo"], "role": role, "link": how})
        g["message_ids"].append(r["id"])
        if r["photo"]:
            g["photos"].append("telegram/" + r["photo"])
        g["tv_links"] += r["tv_links"]
        for p in r["pairs"]:
            if p not in g["pairs_mentioned"]:
                g["pairs_mentioned"].append(p)
        if g["pair"] is None and r["pairs"]:
            g["pair"] = r["pairs"][0]
        g["_last_ts"] = max(g["_last_ts"], r["ts"])
        msg_group[r["id"]] = gi

    def latest_group(pair=None, before=None, window=None):
        for gi in range(len(groups) - 1, -1, -1):
            g = groups[gi]
            if window and before - g["_ts"] > window:
                return None   # groups are time-ordered; nothing older is inside the window
            if pair is None or g["pair"] == pair:
                return gi
        return None

    pending_photos = []   # lone photos waiting to see if a call follows within PHOTO_BEFORE

    for r in rows:
        # flush lone photos that are too old to precede a call
        while pending_photos and r["ts"] - pending_photos[0]["ts"] > PHOTO_BEFORE:
            unassigned.append(pending_photos.pop(0))

        reason = is_call(r)
        if reason:
            gi = new_group(r, reason)
            for p in pending_photos:
                attach(gi, p, "photo", "lone_photo_before_call")
            pending_photos = []
            continue

        # 1) reply chain
        if r["reply"] and r["reply"] in msg_group:
            attach(msg_group[r["reply"]], r, "followup", "reply")
            continue
        # 2) same pair within 48h (most recent call on that pair)
        if r["pairs"]:
            gi = None
            for p in r["pairs"]:
                cand = latest_group(p, r["ts"], PAIR_WINDOW)
                if cand is not None and (gi is None or groups[cand]["_ts"] > groups[gi]["_ts"]):
                    gi = cand
            if gi is not None:
                attach(gi, r, "followup", "same_pair_48h")
                continue
        # 3) pair-less result message right after a call
        if not r["pairs"] and r["is_result"] and not r["bare_media"]:
            gi = latest_group(None, r["ts"], RESULT_WINDOW)
            if gi is not None:
                g = groups[gi]
                # ambiguous if another different-pair call is also open in the window
                others = {x["pair"] for x in groups[max(0, gi - 5):gi]
                          if r["ts"] - x["_ts"] <= RESULT_WINDOW and x["pair"] != g["pair"]}
                attach(gi, r, "followup", "result_after_call")
                if others and "ambiguous_result_link" not in g["flags"]:
                    g["flags"].append("ambiguous_result_link")
                continue
        # 3b) pair-less direction ("Long", "selling here") right after a call -> follow-up
        if not r["pairs"] and r["dir"] and not r["is_chart"]:
            gi = latest_group(None, r["ts"], RESULT_WINDOW)
            if gi is not None:
                attach(gi, r, "followup", "direction_no_pair_after_call")
                continue
        # 4) lone photo / chart link: right after a group's activity -> join; else wait for a call
        if r["bare_media"] or (r["is_chart"] and not r["pairs"] and not r["dir"]):
            if groups and r["ts"] - groups[-1]["_last_ts"] <= PHOTO_AFTER:
                attach(len(groups) - 1, r, "photo", "lone_photo_after_call")
            else:
                pending_photos.append(r)
            continue
        unassigned.append(r)
    unassigned += pending_photos

    # flags
    for g in groups:
        if not g["pair"]:
            g["flags"].append("no_pair")
        if len(g["pairs_mentioned"]) > 1:
            g["flags"].append("multi_pair")
        if not g["direction"]:
            g["flags"].append("no_direction")
        if len(g["message_ids"]) > 15:
            g["flags"].append("burst_many_messages")

    with open(KB / "signal_groups.jsonl", "w", encoding="utf-8") as f:
        for g in groups:
            g = {k: v for k, v in g.items() if not k.startswith("_")}
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    def ukind(r):
        if r["bare_media"] or r["is_chart"]:
            return "orphan_chart"
        if r["is_result"]:
            return "orphan_result"
        if r["pairs"]:
            return "pair_mention_no_call"
        return "chat"
    with open(KB / "unassigned.jsonl", "w", encoding="utf-8") as f:
        for r in sorted(unassigned, key=lambda r: r["id"]):
            f.write(json.dumps({"id": r["id"], "datetime": r["datetime"], "text": r["text"],
                                "photo": r["photo"], "reply": r["reply"], "kind": ukind(r)},
                               ensure_ascii=False) + "\n")

    n_assigned = sum(len(g["message_ids"]) for g in groups)
    print(f"messages {len(rows)} | groups {len(groups)} | in groups {n_assigned} | unassigned {len(unassigned)}")
    assert n_assigned + len(unassigned) == len(rows), "message accounting mismatch"


if __name__ == "__main__":
    main()
