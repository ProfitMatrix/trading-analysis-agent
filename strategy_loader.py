"""
Grid Archive strategy knowledge base loader.

Loads the exported IP from strategy/*.md and serves it as one text block that
grounds the Claude analysis.

The KB is small (~8K tokens), so we inline the text directly rather than using
external file/context services. Reads are cached for the life of the process.
"""

import os
import re
import functools

STRATEGY_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "strategy")


def _sort_key(filename: str):
    # Order by the first number in the name so _01.., 03.., _05.. sort correctly
    # regardless of a leading underscore on some exports.
    m = re.search(r"\d+", filename)
    return (int(m.group()) if m else 9999, filename.lower())


def _label(filename: str) -> str:
    stem = os.path.splitext(filename)[0]
    stem = re.sub(r"^_?\d+[-_]?", "", stem)        # drop leading _01- / 03- etc.
    return stem.replace("-", " ").replace("_", " ").strip().upper()


@functools.lru_cache(maxsize=1)
def load_strategy() -> str:
    """Concatenate all strategy markdown/text files into one grounding block."""
    if not os.path.isdir(STRATEGY_DIR):
        return ""
    files = sorted(
        (f for f in os.listdir(STRATEGY_DIR) if f.lower().endswith((".md", ".txt"))),
        key=_sort_key,
    )
    chunks = []
    for f in files:
        try:
            with open(os.path.join(STRATEGY_DIR, f), "r", encoding="utf-8") as fh:
                text = fh.read().strip()
        except Exception:
            continue
        if text:
            chunks.append(f"### {_label(f)}\n\n{text}")
    return "\n\n".join(chunks)


def strategy_summary() -> str:
    """One-line description for startup logging."""
    text = load_strategy()
    if not text:
        return "strategy KB: EMPTY (no files in strategy/)"
    files = [f for f in os.listdir(STRATEGY_DIR) if f.lower().endswith((".md", ".txt"))]
    return f"strategy KB: {len(files)} files, {len(text):,} chars (~{len(text)//4:,} tokens)"
