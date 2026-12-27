"""Step 5a: load kb/signals_tagged.jsonl and kb/video_chunks.jsonl into a local Chroma store at kb/chroma/.

Collections: "signals" and "lessons". Rebuilt from scratch on every run (safe to re-run after more tagging).
Embeddings: Chroma's default local model (all-MiniLM-L6-v2, ONNX) - nothing leaves the machine.
"""
import json
from pathlib import Path

import chromadb

KB = Path(__file__).resolve().parent
EXCLUDE_FLAGS = {"not_a_call", "grouping_issue"}


def load(name):
    p = KB / name
    return [json.loads(l) for l in open(p, encoding="utf-8")] if p.exists() else []


def meta_clean(d):
    """Chroma metadata: str/int/float/bool only, no None. Lists -> comma strings."""
    out = {}
    for k, v in d.items():
        if v is None:
            continue
        if isinstance(v, list):
            v = ",".join(str(x) for x in v)
        if isinstance(v, (str, int, float, bool)):
            out[k] = v
    return out


def signal_doc(r):
    parts = [f"{r['pair']} {r['direction'] or ''} {r['timeframe']} {r['session']} session",
             f"setup: {r['setup_type']}; concepts: {', '.join(r['concept']) or 'none'}",
             f"evidence: {r['evidence']}"]
    if r.get("chart_notes"):
        parts.append(f"notes: {r['chart_notes']}")
    if r.get("news_context"):
        parts.append(f"news: {r['news_context']}")
    parts.append(f"outcome: {r['outcome']}" + (f" ({r['result_pips']} pips)" if r.get("result_pips") else ""))
    parts.append("messages: " + (r["text"] or "")[:600])
    return "\n".join(parts)


def main():
    client = chromadb.PersistentClient(path=str(KB / "chroma"))
    for name in ("signals", "lessons"):
        try:
            client.delete_collection(name)
        except Exception:
            pass

    sig = client.create_collection("signals", metadata={"hnsw:space": "cosine"})
    rows = [r for r in load("signals_tagged.jsonl") if r["pair"]]
    ids, docs, metas = [], [], []
    for r in rows:
        ids.append(r["signal_id"])
        docs.append(signal_doc(r))
        m = {k: r.get(k) for k in ("source", "datetime", "pair", "direction", "entry", "stop", "targets", "timeframe",
                                   "session", "setup_type", "concept", "outcome", "r_multiple", "result_pips",
                                   "news_context", "message_ids", "photos", "evidence", "confidence", "tagged_by",
                                   "flags")}
        m["year"] = int(r["datetime"][:4])
        m["chart_read"] = r["tagged_by"] != "rules"
        m["usable"] = not (set(r["flags"]) & EXCLUDE_FLAGS)
        metas.append(meta_clean(m))
    for i in range(0, len(ids), 500):
        sig.add(ids=ids[i:i + 500], documents=docs[i:i + 500], metadatas=metas[i:i + 500])

    les = client.create_collection("lessons", metadata={"hnsw:space": "cosine"})
    chunks = load("video_chunks.jsonl")
    if chunks:
        les.add(ids=[c["chunk_id"] for c in chunks], documents=[c["text"] for c in chunks],
                metadatas=[meta_clean({k: v for k, v in c.items() if k not in ("chunk_id", "text")}) for c in chunks])
    print(f"signals: {sig.count()} (skipped {len(load('signals_tagged.jsonl')) - len(rows)} with no pair) | "
          f"lessons: {les.count()}{'' if chunks else ' (video_chunks.jsonl not built yet)'}")


if __name__ == "__main__":
    main()
