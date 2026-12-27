"""Step 5b: retrieval for the agent.

    from kb.retrieve import get_context
    ctx = get_context("XAUUSD", "15m", setup_type="reversal", k=8)

Returns {"signals": [...], "lessons": [...]}; each item has id, score (cosine distance, lower = closer),
metadata and text. Signals are filtered by pair (and setup_type if given), chart-read and usable records first;
timeframe is matched exactly when possible, then topped up with other timeframes for the same pair.
These are historical examples / hypotheses, not proven edges.
"""
from pathlib import Path

import chromadb

KB = Path(__file__).resolve().parent
_client = None


def _col(name):
    global _client
    if _client is None:
        _client = chromadb.PersistentClient(path=str(KB / "chroma"))
    return _client.get_collection(name)


def _query(col, text, where, n):
    if n <= 0:
        return []
    try:
        res = col.query(query_texts=[text], n_results=n, where=where)
    except Exception:
        return []
    return [{"id": i, "score": round(d, 4), "metadata": m, "text": t}
            for i, d, m, t in zip(res["ids"][0], res["distances"][0], res["metadatas"][0], res["documents"][0])]


def get_context(pair, timeframe, setup_type=None, k=8, k_lessons=None, min_confidence=1):
    """Most relevant past signals + lesson chunks for a pair/timeframe (optionally a setup type)."""
    k_lessons = k if k_lessons is None else k_lessons
    query = f"{pair} {timeframe} {setup_type or ''} setup entry stop target levels session"

    base = [{"pair": pair}, {"usable": True}, {"confidence": {"$gte": min_confidence}}]
    if setup_type:
        base.append({"setup_type": setup_type})

    sig = _col("signals")
    seen, signals = set(), []
    # 1) exact timeframe, chart-read  2) any timeframe, chart-read  3) any (text-only tags)
    for extra in ([{"timeframe": timeframe}, {"chart_read": True}], [{"chart_read": True}], []):
        need = k - len(signals)
        if need <= 0:
            break
        # over-fetch, then prefer higher-confidence reads, then closer matches
        hits = [h for h in _query(sig, query, {"$and": base + extra}, need * 4) if h["id"] not in seen]
        hits.sort(key=lambda h: (-h["metadata"].get("confidence", 1), h["score"]))
        for hit in hits[:need]:
            seen.add(hit["id"])
            signals.append(hit)

    lessons = []
    les = _col("lessons")
    if les.count():
        where = {"setup_type": setup_type} if setup_type else None
        lessons = _query(les, f"{pair} {timeframe} {setup_type or ''}", where, k_lessons)
        if len(lessons) < k_lessons and where:
            ids = {x["id"] for x in lessons}
            lessons += [x for x in _query(les, f"{pair} {timeframe} {setup_type or ''}", None, k_lessons)
                        if x["id"] not in ids][: k_lessons - len(lessons)]
    return {"signals": signals, "lessons": lessons}


def format_context(pair, timeframe, setup_type=None, k=6):
    """Compact text block for a prompt: past Flip King examples for this pair (+ lesson snippets)."""
    ctx = get_context(pair, timeframe, setup_type, k=k, k_lessons=3)
    out = [f"PAST FLIP KING EXAMPLES - {pair} (historical hypotheses, not proven edges; losses under-reported):"]
    for s in ctx["signals"]:
        m = s["metadata"]
        out.append(f"- [{s['id']}] {m.get('datetime', '')[:10]} {m.get('direction', '')} {m.get('timeframe')} "
                   f"{m.get('setup_type')} ({m.get('concept', '')}) conf {m.get('confidence')}: {m.get('evidence', '')} "
                   f"-> {m.get('outcome')}")
    for l in ctx["lessons"]:
        out.append(f"- [lesson {l['id']}] {l['text'][:300]}")
    return "\n".join(out)


if __name__ == "__main__":
    import json, sys
    args = sys.argv[1:] or ["XAUUSD", "15m", "reversal"]
    ctx = get_context(args[0], args[1], args[2] if len(args) > 2 else None, k=5)
    for s in ctx["signals"]:
        m = s["metadata"]
        print(f"{s['id']:9} {s['score']:.3f} {m.get('datetime','')[:10]} {m.get('timeframe')} {m.get('setup_type'):12} "
              f"c{m.get('confidence')} {m.get('outcome')} | {m.get('evidence','')[:90]}")
    print(f"lessons: {len(ctx['lessons'])}")
