"""
The Grid Archive Pro Tier — Streamlit dashboard.

Run:  streamlit run dashboard.py     (from C:\\TradingAgent)

This is a thin UI over the existing agent. It imports the real functions and
never reimplements analysis logic:
    pipeline.run_pipeline      → full Claude analysis report (standard or MT5 data)
    market_data / mt5_data     → quick data look, either source
    signal_score               → deterministic 0-100 score + suggestion label
    live_setups.detect_live_setups              → active setups now
    playbook_loader / backtester → read or regenerate the backtested edge
    compare.run                → prior snapshot vs fresh data, AI-adjusted plan
    discover.run_strategy_discovery → deterministic MT5 strategy discovery engine
    report_store                → snapshots history
HTML reports are read straight from config.REPORTS_DIR.
"""
import os
import glob
from datetime import datetime

import streamlit as st

from config import DEFAULT_SYMBOLS, REPORTS_DIR, BASE_DIR, DATA_SOURCE
from pipeline import run_pipeline, api_key_ok

st.set_page_config(page_title="Grid Archive — Trading Agent", page_icon="📈", layout="wide")


# ── helpers ──────────────────────────────────────────────────────────────────
def _list_reports():
    """Newest-first list of generated report/comparison HTML files."""
    files = glob.glob(os.path.join(REPORTS_DIR, "report_*.html")) + \
            glob.glob(os.path.join(REPORTS_DIR, "comparison_*.html"))
    return sorted(files, key=lambda p: os.path.getmtime(p), reverse=True)


def _render_html_file(path: str, height: int = 900):
    # st.iframe serves the file in a sandboxed, scrollable frame — right for a
    # self-contained report document (its CSS won't leak into the dashboard).
    st.iframe(path, height=height)


def _parse_symbols(raw: str) -> list:
    return [s.upper() for s in raw.replace(",", " ").split() if s.strip()]


def _query_param(name: str, default: str = "") -> str:
    """Read one Streamlit query param in a version-tolerant way."""
    try:
        val = st.query_params.get(name, default)
    except Exception:
        val = st.experimental_get_query_params().get(name, [default])
    if isinstance(val, list):
        return val[0] if val else default
    return val or default


def _data_source_picker(key: str) -> str:
    label = st.radio(
        "Execution feed", ["Standard (yfinance + Twelve Data)", "MetaTrader 5 (broker prices + context feeds)"],
        index=0 if DATA_SOURCE != "mt5" else 1, key=key, horizontal=True,
    )
    return "mt5" if "MetaTrader" in label else "standard"


def _render_scorecard(signal_scores: dict):
    if not signal_scores:
        return
    rows = sorted(signal_scores.values(), key=lambda s: -s["score"])
    st.dataframe(
        [{
            "pair": s["symbol"], "score": s["score"], "suggestion": s["label"],
            "direction": s["direction"], "why": " | ".join(s.get("reasons", [])[:2]),
        } for s in rows],
        width='stretch', hide_index=True,
    )


def _render_signals(live_setups: list, watch_zones: list):
    """Straight signals table: LIVE EXECUTION (from live_setups) + ARMED/PENDING
    (from watch_zones) — entry/exit levels and whether it's actionable now."""
    rows = []
    for s in live_setups or []:
        rows.append({
            "status": "LIVE EXECUTION", "pair": s["pair"], "tf": s["tf"], "dir": s["dir"].upper(),
            "entry": s.get("entry"), "stop": s.get("stop"),
            "target": s.get("zone_to_zone_target") or (s.get("fixed_targets") or [None])[0],
            "confluence": s.get("confluence"), "note": s["setup"],
        })
    for z in watch_zones or []:
        rows.append({
            "status": z["status"], "pair": z["pair"], "tf": z["tf"], "dir": z["dir"].upper(),
            "entry": z.get("level"), "stop": z.get("illustrative_stop"), "target": None,
            "confluence": z.get("confluence"), "note": z.get("note", ""),
        })
    if not rows:
        st.info("No live setups right now on 1h/4h/1d.")
        return
    order = {"LIVE EXECUTION": 0, "ARMED": 1, "PENDING": 2}
    rows.sort(key=lambda r: (order.get(r["status"], 3), -(r["confluence"] or 0)))
    st.dataframe(rows, width='stretch', hide_index=True)


# ── sidebar ──────────────────────────────────────────────────────────────────
st.sidebar.title("📈 Grid Archive")
_mode_options = [
    "Run Analysis", "Quick Look", "Reports", "Compare Reports", "Strategy Discovery",
    "Backtest Playbook", "Snapshots",
]
_requested_mode = _query_param("mode", "")
_mode_index = _mode_options.index(_requested_mode) if _requested_mode in _mode_options else 0
mode = st.sidebar.radio("Mode", _mode_options, index=_mode_index)
st.sidebar.caption(f"Reports dir:\n`{REPORTS_DIR}`")
if not api_key_ok():
    st.sidebar.error("ANTHROPIC_API_KEY not set in .env — analysis is disabled.")


# ── Mode: Run Analysis ───────────────────────────────────────────────────────
if mode == "Run Analysis":
    st.header("Run full analysis")
    st.write("Runs the complete pipeline (market data → R stats → charts → live setups → "
             "signal scorecard → Claude → HTML report) and shows the report below.")

    raw = st.text_input("Symbols (space/comma separated)", value=" ".join(DEFAULT_SYMBOLS))
    symbols = _parse_symbols(raw)
    st.caption(f"{len(symbols)} symbol(s): {', '.join(symbols) if symbols else '—'}")

    source = _data_source_picker("run_source")

    run = st.button("▶ Run analysis", type="primary", disabled=not (api_key_ok() and symbols))
    if run:
        bar = st.progress(0.0)
        status = st.empty()

        def _progress(label, frac):
            status.write(f"**{label}**")
            bar.progress(min(max(frac, 0.0), 1.0))

        try:
            with st.spinner("Running the Grid Archive pipeline…"):
                result = run_pipeline(symbols, progress=_progress, open_browser=False, data_source=source)
            bar.progress(1.0)
            status.success(f"Done — report saved: {os.path.basename(result['report_path'])}")
            n_setups = len(result.get("live_setups", []))
            st.caption(f"Active setups detected: {n_setups}  |  "
                       f"Execution feed: {result.get('data_source')}")
            st.subheader("Signal scorecard")
            _render_scorecard(result.get("signal_scores", {}))
            st.subheader("Signals — entry / exit / status")
            _render_signals(result.get("live_setups", []), result.get("watch_zones", []))
            st.subheader("Full report")
            _render_html_file(result["report_path"])
        except Exception as e:
            status.error(f"Pipeline failed: {e}")
            st.exception(e)


# ── Mode: Quick Look ─────────────────────────────────────────────────────────
elif mode == "Quick Look":
    st.header("Quick look (no AI)")
    st.write("Fast market-data snapshot, signal score, and active setups for a symbol — "
             "no Claude calls.")

    raw = st.text_input("Symbols", value="XAUUSD")
    symbols = _parse_symbols(raw)
    source = _data_source_picker("quicklook_source")

    if st.button("Fetch", type="primary", disabled=not symbols):
        # Lazy import so the rest of the app loads even if a data dep is missing.
        from market_data import build_summary
        from live_setups import detect_live_setups
        from signal_score import score_symbol
        if source == "mt5":
            from mt5_data import get_market_data
        else:
            from market_data import get_market_data

        raw_map = {}
        summaries = []
        for sym in symbols:
            with st.spinner(f"Fetching {sym}…"):
                try:
                    data = get_market_data(sym)
                    raw_map[sym] = data
                    summ = build_summary(sym, data)
                    summaries.append(summ)
                except Exception as e:
                    st.error(f"{sym}: {e}")
                    continue

            st.subheader(f"{sym}  ·  {summ.get('asset_class','')}")
            cols = st.columns(4)
            cols[0].metric("Price", summ.get("current_price"))
            cols[1].metric("Source", summ.get("current_price_source") or "—")
            cols[2].metric("Data quality", summ.get("data_quality", "—"))

            tfs = summ.get("timeframes", {})
            if tfs:
                rows = []
                for tf, t in tfs.items():
                    rows.append({
                        "tf": tf,
                        "close": t.get("close"),
                        "chg%": t.get("change_pct"),
                        "rsi": t.get("rsi"),
                        "rsi_signal": t.get("rsi_signal"),
                        "ema_trend": t.get("ema_trend"),
                        "adx": t.get("adx"),
                        "macd": t.get("macd_signal"),
                        "src": t.get("source"),
                    })
                st.dataframe(rows, width='stretch', hide_index=True)

        if raw_map:
            st.subheader("Active setups (live)")
            setups = []
            try:
                setups = detect_live_setups(raw_map, tfs=("1h", "4h", "1d"))
                if setups:
                    st.dataframe(
                        [{
                            "pair": s.get("pair"), "tf": s.get("tf"),
                            "setup": s.get("setup"), "side": s.get("side"),
                            "regime": s.get("regime"), "bars_ago": s.get("bars_ago"),
                            "has_edge": bool(s.get("stats")),
                        } for s in setups],
                        width='stretch', hide_index=True,
                    )
                else:
                    st.info("No active setups on 1h/4h/1d right now.")
            except Exception as e:
                st.warning(f"Live setup detection skipped: {e}")

            st.subheader("Signal scorecard")
            scores = {summ["symbol"]: score_symbol(summ["symbol"], summ, setups, {}) for summ in summaries}
            _render_scorecard(scores)


# ── Mode: Reports ────────────────────────────────────────────────────────────
elif mode == "Reports":
    st.header("Generated reports")
    files = _list_reports()
    if not files:
        st.info(f"No reports found in {REPORTS_DIR}. Run an analysis first.")
    else:
        labels = [f"{os.path.basename(p)}  ·  {datetime.fromtimestamp(os.path.getmtime(p)):%Y-%m-%d %H:%M}"
                  for p in files]
        idx = st.selectbox("Pick a report", range(len(files)), format_func=lambda i: labels[i])
        chosen = files[idx]
        with open(chosen, "rb") as f:
            st.download_button("⬇ Download HTML", f, file_name=os.path.basename(chosen), mime="text/html")
        _render_html_file(chosen)


# ── Mode: Compare Reports ────────────────────────────────────────────────────
elif mode == "Compare Reports":
    st.header("Compare a prior snapshot vs fresh data")
    st.write("Diffs a saved snapshot's plan against current market data and asks Claude "
             "what played out, what's still developing, and what the adjusted plan is.")
    from report_store import list_snapshots, load_snapshot

    snaps = list_snapshots()
    if not snaps:
        st.info("No snapshots yet — they're saved automatically after each analysis run.")
    else:
        ordered = snaps[::-1]
        labels = [os.path.basename(p) for p in ordered]
        idx = st.selectbox("Snapshot to compare against", range(len(ordered)), format_func=lambda i: labels[i])
        chosen = ordered[idx]
        prior = load_snapshot(chosen)
        st.caption(f"Created {prior.get('created','')} · symbols: {', '.join(prior.get('symbols', []))}")

        run = st.button("▶ Run comparison", type="primary", disabled=not api_key_ok())
        if run:
            import compare
            with st.spinner("Fetching fresh data and asking Claude for the comparison…"):
                try:
                    out = compare.run(chosen, dry=False, open_browser=False)
                    st.success(f"Done — saved: {os.path.basename(out)}")
                    _render_html_file(out)
                except Exception as e:
                    st.error(f"Comparison failed: {e}")
                    st.exception(e)


# ── Mode: Discover Strategy ───────────────────────────────────────────────────
elif mode == "Strategy Discovery":
    st.header("Strategy discovery briefing")
    st.write("Mines MT5 price history for repeatable Grid Archive behavior patterns around "
             "zones first — sweeps, reclaims, failed breakouts, compression breaks, and "
             "retests — then validates them through OOS / walk-forward / permutation / "
             "deflated-Sharpe gates. The 286 condition-combo scan is supporting evidence.")

    from config import DISCOVERY_SYMBOLS
    import discover

    st.info("Gold research mode: start with XAUUSD, keep MT5 open, and make sure your broker's gold symbol is visible in Market Watch.")
    quick = st.columns(3)
    if quick[0].button("Gold only (XAUUSD)", type="secondary"):
        st.query_params["mode"] = "Strategy Discovery"
        st.query_params["symbols"] = "XAUUSD"
        st.rerun()
    if quick[1].button("Gold + NAS100", type="secondary"):
        st.query_params["mode"] = "Strategy Discovery"
        st.query_params["symbols"] = "XAUUSD NAS100"
        st.rerun()
    if quick[2].button("Open saved briefing", type="secondary"):
        st.query_params["mode"] = "Strategy Discovery"
        st.rerun()

    default_symbols = _query_param("symbols", " ".join(DISCOVERY_SYMBOLS))
    raw = st.text_input("Symbols", value=default_symbols, key="disc_symbols")
    symbols = _parse_symbols(raw)
    metric_cols = st.columns(4)
    metric_cols[0].metric("Primary search", "Zone behavior", "new pattern mining")
    metric_cols[1].metric("Entry TF", "15M", "next-bar entry")
    metric_cols[2].metric("Stop", "2x ATR", "adaptive")
    metric_cols[3].metric("Target", "Next zone", "min 1.5R")
    st.caption("Pattern families: zone sweep/reclaim, failed breakout re-entry, compression breakout, retest continuation, first-touch rejection.")
    st.caption("Validation: OOS win rate, 5-window walk-forward, 500-permutation test, deflated Sharpe.")
    st.caption("Briefing: one primary/alternate per symbol, followed by overall best opportunity.")

    if st.button("▶ Run discovery now", type="primary", disabled=not symbols):
        with st.spinner("Running MT5 strategy discovery…"):
            try:
                result = discover.run_strategy_discovery(symbols, persist=True)
                st.success(f"Done — {len(result['validated'])} validated behavior pattern(s). "
                           f"Behavior candidates: {result.get('behavior_candidate_count', 0)}. "
                           f"Supporting condition combos checked: {result.get('condition_candidate_count', 0)}.")
                st.caption(f"Saved: {discover.DISCOVERED_PATH}")
            except Exception as e:
                st.error(f"Discovery failed: {e}")
                st.exception(e)

    saved = discover.load_discovered()
    if not saved:
        st.info("No discovered.json yet. Run discovery above.")
    else:
        briefing = saved.get("briefing", {})
        st.subheader("Briefing")
        st.write(briefing.get("summary", ""))
        for sym, block in (briefing.get("per_symbol") or {}).items():
            st.markdown(f"### {sym}")
            cols = st.columns(2)
            for label, col in (("Primary", cols[0]), ("Alternate", cols[1])):
                item = block.get(label.lower())
                if not item:
                    col.info(f"{label}: NO TRADE")
                    continue
                stats = item.get("stats", {})
                col.metric(label, "READY")
                col.write(item.get("pattern_name") or " + ".join(item.get("conditions", [])))
                if item.get("rule"):
                    col.caption(item["rule"])
                col.caption(f"n={stats.get('n')} | win={stats.get('win_rate')} | "
                            f"expR={stats.get('expectancy_r')} | PF={stats.get('profit_factor')} | "
                            f"DSR={stats.get('deflated_sharpe')}")
        if briefing.get("overall_best"):
            st.subheader("Overall best opportunity")
            best = briefing["overall_best"]
            st.write(f"**{best['symbol']}** — {best.get('pattern_name') or ', '.join(best.get('conditions', []))}")
            if best.get("rule"):
                st.info(best["rule"])
            st.json(best.get("stats", {}))

        with st.expander("Validated behavior patterns"):
            rows = []
            for item in saved.get("validated", []):
                s = item.get("stats", {})
                rows.append({
                    "symbol": item.get("symbol"),
                    "pattern": item.get("pattern_name"),
                    "direction": item.get("direction"),
                    "rule": item.get("rule"),
                    "n": s.get("n"),
                    "win_rate": s.get("win_rate"),
                    "oos_win": (s.get("oos") or {}).get("win_rate"),
                    "expectancy_r": s.get("expectancy_r"),
                    "profit_factor": s.get("profit_factor"),
                    "wf_pass": (s.get("walk_forward") or {}).get("pass_rate"),
                    "pvalue": s.get("permutation_pvalue"),
                    "dsr": s.get("deflated_sharpe"),
                })
            st.dataframe(rows, width='stretch', hide_index=True)

        with st.expander("Supporting condition-combo research"):
            support_rows = []
            for item in saved.get("supporting_condition_combos", []):
                s = item.get("stats", {})
                support_rows.append({
                    "symbol": item.get("symbol"),
                    "conditions": " + ".join(item.get("conditions", [])),
                    "n": s.get("n"),
                    "win_rate": s.get("win_rate"),
                    "expectancy_r": s.get("expectancy_r"),
                    "dsr": s.get("deflated_sharpe"),
                })
            if support_rows:
                st.dataframe(support_rows, width='stretch', hide_index=True)
            else:
                st.info("No supporting condition combo passed all validation gates yet.")

# ── Mode: Backtest Playbook ──────────────────────────────────────────────────
elif mode == "Backtest Playbook":
    st.header("Backtest playbook (historical edge)")
    from playbook_loader import playbook_meta, _load  # _load reads the JSON (cached)

    with st.expander("▶ Run a new backtest"):
        st.write("Recomputes the playbook from price history and overwrites "
                 "`backtest_playbook.json` — the file the live agent reads for backtested edge.")
        raw = st.text_input("Symbols", value=" ".join(DEFAULT_SYMBOLS), key="bt_symbols")
        bt_symbols = _parse_symbols(raw)
        bt_tfs = st.multiselect("Timeframes", ["1h", "4h", "1d"], default=["1h", "4h", "1d"])
        persist = st.checkbox("Overwrite backtest_playbook.json", value=True)
        run_bt = st.button("▶ Run backtest", type="primary", disabled=not (bt_symbols and bt_tfs))
        if run_bt:
            import backtester
            with st.spinner(f"Backtesting {len(bt_symbols)} symbol(s) on {', '.join(bt_tfs)}…"):
                try:
                    out_path = os.path.join(BASE_DIR, "backtest_playbook.json")
                    new_pb = backtester.run_backtest(bt_symbols, bt_tfs, persist=persist, out=out_path)
                    if persist:
                        _load.cache_clear()
                    st.success(f"Backtest complete — {len(new_pb.get('buckets', []))} bucket(s), "
                               f"{new_pb.get('total_trades', '?')} trades.")
                    st.rerun()
                except Exception as e:
                    st.error(f"Backtest failed: {e}")
                    st.exception(e)

    meta = playbook_meta()
    pb = _load()
    if not pb:
        st.info("No backtest_playbook.json found. Run a backtest above, or with:  python backtester.py")
    else:
        c = st.columns(3)
        c[0].metric("Total trades", meta.get("total_trades", "—"))
        c[1].metric("Buckets", len(pb.get("buckets", [])))
        c[2].metric("Generated", str(meta.get("generated_at", "—"))[:19])

        buckets = pb.get("buckets", [])
        pairs = sorted({b["pair"] for b in buckets})
        tfs   = sorted({b["tf"] for b in buckets})

        f1, f2, f3, f4 = st.columns(4)
        sel_pairs = f1.multiselect("Pair", pairs, default=pairs)
        sel_tfs   = f2.multiselect("Timeframe", tfs, default=tfs)
        min_n     = f3.number_input("Min sample (n)", min_value=0, value=20, step=5)
        oos_only  = f4.checkbox("OOS survivors only", value=False)

        rows = [
            {
                "pair": b["pair"], "tf": b["tf"], "setup": b["setup"], "regime": b["regime"],
                "n": b["n"], "win_rate": b["win_rate"], "expectancy_r": b["expectancy_r"],
                "expectancy_scaled_r": b.get("expectancy_scaled_r"),
                "profit_factor": b.get("profit_factor"), "confidence": b.get("confidence"),
                "oos_survivor": b.get("oos_survivor"),
            }
            for b in buckets
            if b["pair"] in sel_pairs and b["tf"] in sel_tfs and b["n"] >= min_n
            and (not oos_only or b.get("oos_survivor"))
        ]
        rows.sort(key=lambda r: (r["expectancy_r"] or 0), reverse=True)
        st.caption(f"{len(rows)} bucket(s) match")
        st.dataframe(rows, width='stretch', hide_index=True)


# ── Mode: Snapshots ──────────────────────────────────────────────────────────
elif mode == "Snapshots":
    st.header("Snapshots history")
    from report_store import list_snapshots, load_snapshot

    snaps = list_snapshots()
    if not snaps:
        st.info("No snapshots yet — they're saved automatically after each analysis.")
    else:
        labels = [os.path.basename(p) for p in snaps][::-1]
        ordered = snaps[::-1]
        idx = st.selectbox("Pick a snapshot", range(len(ordered)), format_func=lambda i: labels[i])
        snap = load_snapshot(ordered[idx])
        st.caption(f"Created {snap.get('created','')} · model {snap.get('model','')} · "
                   f"symbols: {', '.join(snap.get('symbols', []))}")
        with st.expander("AI plan"):
            st.markdown(snap.get("plan", "_(none)_"))
        st.subheader("Per-symbol signals")
        st.json(snap.get("per_symbol", {}))
