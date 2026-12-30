"""
Playbook loader (Phase 3).

Reads backtest_playbook.json and answers: "for a setup just detected live
(pair × timeframe × setup × regime), what is its historical edge?"

Matching prefers the exact regime bucket, then falls back to the regime=ALL rollup.
Returns None when there is no sample yet (the live block then flags it as unproven).
"""

import os
import json
import functools

_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "backtest_playbook.json")


@functools.lru_cache(maxsize=1)
def _load() -> dict:
    if not os.path.exists(_PATH):
        return {}
    try:
        with open(_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def playbook_meta() -> dict:
    pb = _load()
    if not pb:
        return {}
    return {k: pb.get(k) for k in ("generated_at", "total_trades", "timeframes")}


def lookup_stats(pair: str, tf: str, setup: str, regime: str,
                 min_regime_n: int = 20) -> dict | None:
    pb = _load()
    buckets = pb.get("buckets", [])

    def find(want):
        for b in buckets:
            if (b["pair"] == pair and b["tf"] == tf
                    and b["setup"] == setup and b["regime"] == want):
                return b
        return None

    # Use the regime-specific bucket only if it has enough samples to be meaningful;
    # otherwise fall back to the ALL rollup (consistent with the setup-level OOS flag).
    rb = find(regime)
    if rb and rb.get("n", 0) >= min_regime_n:
        return rb
    return find("ALL") or rb
