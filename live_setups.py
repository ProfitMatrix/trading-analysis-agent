"""
Live Grid Archive setup detection + playbook tagging (Phase 3).

Runs the SAME no-lookahead detectors the backtester uses, but on the most recent
closed bars of each timeframe, to surface setups that are active right now. Each is
tagged with its historical edge (from backtest_playbook.json) so the step-4/5 models
rank by probability × R instead of by vibes.

Reuses the raw_data_map already fetched in step 2 — no extra network calls.
"""

import csv
import os
from datetime import datetime

import pandas as pd

from structure import DetectConfig, find_swings, atr, ema, htf_bias_array, detect_all
from backtester import rolling_hurst, rolling_vol_regime, hurst_regime, MIN_BARS
from playbook_loader import lookup_stats, playbook_meta

RECENT_BARS = 3   # a setup is "active" if it triggered within the last N closed bars

SIGNAL_LOG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", "signal_log.csv")


def detect_live_setups(raw_data_map: dict, tfs=("1h", "4h", "1d"), cfg: DetectConfig = None) -> list:
    cfg = cfg or DetectConfig()
    out = []
    for sym, data in raw_data_map.items():
        if not isinstance(data, dict):
            continue
        ac = data.get("asset_class", "")
        for tf in tfs:
            df = data.get(tf)
            if not isinstance(df, pd.DataFrame) or len(df) < MIN_BARS:
                continue
            swings = find_swings(df, cfg.swing_left, cfg.swing_right)
            atr_arr = atr(df, cfg.atr_period)
            ema_arr = ema(df, cfg.htf_ema)
            htf_bias = htf_bias_array(df, tf, cfg)
            close = df["Close"].to_numpy(float)
            long_win = min(252, max(60, len(df) // 3))
            hurst_arr = rolling_hurst(close, window=min(120, long_win))
            vol_arr = rolling_vol_regime(close, short=20, long=long_win)

            n = len(df)
            for i in range(n - 1, max(n - 1 - RECENT_BARS, 0) - 1, -1):
                s = detect_all(df, swings, atr_arr, i, cfg, ema_arr, htf_bias)
                if not s:
                    continue
                regime = hurst_regime(hurst_arr[i])
                s.update(
                    pair=sym, tf=tf, asset_class=ac, bars_ago=n - 1 - i,
                    entry_ts=str(df.index[i]),
                    regime=regime, vol_regime=str(vol_arr[i]),
                    stats=lookup_stats(sym, tf, s["setup"], regime),
                )
                out.append(s)
                break   # only the most-recent active setup per (symbol, timeframe)
    return out


def _edge_str(stats: dict | None) -> str:
    if not stats:
        return "NO historical sample yet -- unproven, treat with caution"
    if stats.get("oos_survivor"):
        oos = "OOS:SURVIVED (edge held out-of-sample)"
    elif stats.get("oos_tested"):
        oos = "OOS:FAILED (edge did NOT hold out-of-sample -- likely curve-fit; do not rely on it)"
    else:
        oos = "OOS:untested (too few trades to validate)"
    return (f"N={stats['n']}  win={stats['win_rate']*100:.0f}%  "
            f"exp={stats['expectancy_r']:+.2f}R  scaled={stats.get('expectancy_scaled_r',0):+.2f}R  "
            f"PF={stats['profit_factor']}  conf={stats['confidence']}  | {oos}")


def _rank(s: dict) -> tuple:
    st = s.get("stats") or {}
    # survivors first, then by expectancy
    return (0 if st.get("oos_survivor") else 1, -st.get("expectancy_r", -999))


def format_live_block(setups: list) -> str:
    if not setups:
        return ""
    meta = playbook_meta()
    lines = ["=== ACTIVE GRID ARCHIVE SETUPS (detected now, tagged with backtested edge) ==="]
    if meta:
        lines.append(f"(edge from backtest {meta.get('generated_at', '?')}, "
                     f"{meta.get('total_trades', '?')} trades)")
    for s in sorted(setups, key=_rank):
        tgt = s.get("zone_to_zone_target")
        tgt_s = f"{tgt:.6g}" if tgt is not None else "n/a"
        fixed = ", ".join(f"{m:g}R={t:.6g}"
                          for m, t in zip(s["r_multiples"], s["fixed_targets"]))
        refs = ", ".join(s.get("confluence_refs", [])) or "none"
        fib = (f" | 88.6 {s['fib_886']:.6g} | invalidation(100%) {s['fib_100']:.6g}"
               if s.get("fib_886") is not None else "")
        lines += [
            f"- {s['pair']} {s['tf'].upper()} {s['dir'].upper()}  [{s['setup']}]  "
            f"({s['bars_ago']} bar(s) ago; regime {s['regime']}/{s['vol_regime']}; "
            f"confluence {s['confluence']}/100: {refs})",
            f"    entry {s['entry']:.6g} | stop {s['stop']:.6g} | zone-target {tgt_s}{fib}",
            f"    fixed-R suggestions: {fixed}",
            f"    HISTORICAL EDGE: {_edge_str(s.get('stats'))}",
        ]
    lines.append(
        "Ranking rule: trust ONLY setups marked OOS:SURVIVED (the edge held on unseen, "
        "out-of-sample data). Treat OOS:FAILED as a warning -- those looked good in-sample "
        "but did not persist (curve-fit). Note: scaled (1R/2R/runner) exits historically "
        "UNDERperform running the full position to the zone-to-zone target -- prefer the "
        "zone target. Unproven/untested setups: paper only."
    )
    return "\n".join(lines)


_LOG_FIELDS = ["run_ts", "entry_ts", "pair", "tf", "setup", "dir", "bars_ago",
               "entry", "stop", "zone_target", "tp_1R", "tp_2R", "tp_3R",
               "confluence", "regime", "vol_regime",
               "oos_survivor", "hist_exp_r", "hist_conf"]


def log_signals(setups: list, path: str = SIGNAL_LOG) -> int:
    """Append today's detected setups to a CSV for forward scoring vs the backtest.
    Deduped on (entry_ts, pair, tf, setup) so re-runs don't double-log the same signal.
    Returns the number of NEW rows written."""
    if not setups:
        return 0
    os.makedirs(os.path.dirname(path), exist_ok=True)
    seen = set()
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                seen.add((row["entry_ts"], row["pair"], row["tf"], row["setup"]))
    run_ts = datetime.now().isoformat(timespec="seconds")
    new = 0
    need_header = (not os.path.exists(path)) or os.path.getsize(path) == 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=_LOG_FIELDS)
        if need_header:
            w.writeheader()
        for s in setups:
            key = (str(s.get("entry_ts")), s["pair"], s["tf"], s["setup"])
            if key in seen:
                continue
            st = s.get("stats") or {}
            ft = s.get("fixed_targets", [])
            w.writerow({
                "run_ts": run_ts, "entry_ts": s.get("entry_ts"),
                "pair": s["pair"], "tf": s["tf"], "setup": s["setup"], "dir": s["dir"],
                "bars_ago": s.get("bars_ago"), "entry": s["entry"], "stop": s["stop"],
                "zone_target": s.get("zone_to_zone_target"),
                "tp_1R": ft[0] if len(ft) > 0 else None,
                "tp_2R": ft[1] if len(ft) > 1 else None,
                "tp_3R": ft[2] if len(ft) > 2 else None,
                "confluence": s.get("confluence"), "regime": s.get("regime"),
                "vol_regime": s.get("vol_regime"),
                "oos_survivor": st.get("oos_survivor"),
                "hist_exp_r": st.get("expectancy_r"), "hist_conf": st.get("confidence"),
            })
            seen.add(key)
            new += 1
    return new
