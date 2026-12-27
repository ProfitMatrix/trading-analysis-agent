"""Step 4b: cut the finished video transcripts into lesson chunks for Chroma.

Reads videos/<video>.txt ([seconds] text per line) and writes kb/video_chunks.jsonl:
~350-word chunks with a 60-word overlap, so a teaching point split across a chunk
boundary still appears whole in one of them. load_chroma.py loads the file into
the "lessons" collection, which kb/retrieve.py already serves to the report.

Both the transcripts and this file are proprietary course material and are gitignored.
"""
import glob
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "kb" / "video_chunks.jsonl"
WORDS, OVERLAP = 350, 60


def _hms(s: int) -> str:
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}"


def chunks_for(path: Path) -> list[dict]:
    m = re.search(r"Call (\d+)", path.name)
    call = int(m.group(1)) if m else 0
    words = []  # (seconds, word)
    for line in path.read_text(encoding="utf-8").splitlines():
        lm = re.match(r"\[(\d+)\]\s?(.*)", line)
        if lm:
            words += [(int(lm.group(1)), w) for w in lm.group(2).split()]
    out, i, n = [], 0, 0
    while i < len(words):
        win = words[i:i + WORDS]
        start, end = win[0][0], win[-1][0]
        out.append({
            "chunk_id": f"call{call}_{n:03d}",
            "source": "mentorship_video",
            "video": path.name.replace(".txt", ""),
            "call": call,
            "start_s": start,
            "end_s": end,
            "timestamp": _hms(start),
            "text": f"[Mentorship call {call} @ {_hms(start)}] " + " ".join(w for _, w in win),
        })
        n += 1
        if i + WORDS >= len(words):
            break
        i += WORDS - OVERLAP
    return out


def main():
    rows = []
    for p in sorted(glob.glob(str(ROOT / "videos" / "*.txt"))):
        p = Path(p)
        if p.stat().st_size == 0:
            continue
        c = chunks_for(p)
        print(f"{p.name}: {len(c)} chunks")
        rows += c
    with open(OUT, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"wrote {len(rows)} chunks -> {OUT}")


if __name__ == "__main__":
    main()
