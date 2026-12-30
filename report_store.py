"""
Structured report snapshots — so reports are comparable over time.
Each run saves a JSON snapshot (price + provenance + key signals per symbol,
plus the AI's plan). compare.py diffs a prior snapshot against fresh data.
"""
import os
import json
import glob
from datetime import datetime
from config import REPORTS_DIR

SNAP_DIR = os.path.join(REPORTS_DIR, "snapshots")

_KEEP = ("close", "change_pct", "rsi", "rsi_signal", "ema_trend", "adx",
         "trend_strength", "macd_signal", "bb_signal", "support", "resistance", "source")


def _compact(tech: dict) -> dict:
    tfs = tech.get("timeframes", {})
    signals = {}
    for tf in ("1d", "4h", "1h"):
        t = tfs.get(tf)
        if t:
            signals[tf] = {k: t.get(k) for k in _KEEP if k in t}
    return {
        "asset_class":  tech.get("asset_class"),
        "price":        tech.get("current_price"),
        "price_source": tech.get("current_price_source"),
        "divergence":   tech.get("divergence"),
        "data_quality": tech.get("data_quality"),
        "signals":      signals,
    }


def save_snapshot(tech_summaries: list, analysis: dict, path: str | None = None) -> str:
    os.makedirs(SNAP_DIR, exist_ok=True)
    ts = datetime.now()
    snap = {
        "timestamp":  ts.isoformat(),
        "created":    ts.strftime("%Y-%m-%d %H:%M"),
        "symbols":    [t["symbol"] for t in tech_summaries],
        "model":      analysis.get("model"),
        "plan":       analysis.get("analysis", ""),
        "plans":      analysis.get("plans", []),     # structured entry/stop/targets (plan_tracker.py)
        "per_symbol": {t["symbol"]: _compact(t) for t in tech_summaries},
    }
    path = path or os.path.join(SNAP_DIR, f"snapshot_{ts.strftime('%Y%m%d_%H%M%S')}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(snap, f, indent=2, default=str)
    return path


def list_snapshots() -> list[str]:
    return sorted(glob.glob(os.path.join(SNAP_DIR, "snapshot_*.json")))


def latest_snapshot() -> str | None:
    snaps = list_snapshots()
    return snaps[-1] if snaps else None


def load_snapshot(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
