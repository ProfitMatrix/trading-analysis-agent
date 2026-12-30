"""
The Grid Archive Pro Tier — analysis pipeline (importable).

The full single-symbol/multi-symbol analysis flow lives here as `run_pipeline()`
so it can be driven from the CLI (`main.py`) or the Streamlit dashboard without going through interactive prompts.

`main.py` is now just: banner → pick symbols → `run_pipeline(symbols)`.
"""
import os
import webbrowser
from datetime import datetime

import config
from config import ANTHROPIC_API_KEY, CHART_TIMEFRAMES, DATA_SOURCE
from chart_generator import generate_charts
from r_analyzer import r_analyze_all, get_exhaustion_confluence
from market_data import build_summary, tv_to_yf
from market_data import get_market_data as get_market_data_standard
from sentiment import get_sentiment
from external_data import fetch_all_external_data
from market_status import get_market_status
from analyzer import analyze_all_pairs, claude_cli_available
from trend_bias import trend_bias_all, format_trend_block
from entry_scan import entry_scan_all, format_entry_block
from report_generator import generate_report
from report_store import save_snapshot, latest_snapshot, load_snapshot
from plan_tracker import parse_plans, prior_status, format_prior_block, compare_plans
from live_setups import detect_live_setups, format_live_block, log_signals
from signal_score import score_all
from cross_check import cross_check_all, format_cross_block, feed_line
from positions import account_snapshot, format_positions_block


def api_key_ok() -> bool:
    """True when the chosen Claude backend is usable: the Claude Code CLI for
    membership mode, otherwise an ANTHROPIC_API_KEY."""
    if config.AI_MODE == "membership":
        return claude_cli_available()
    return bool(ANTHROPIC_API_KEY) and ANTHROPIC_API_KEY != "YOUR_ANTHROPIC_API_KEY_HERE"


def run_pipeline(symbols, progress=None, open_browser=False, upload=False, data_source=None) -> dict:
    """Run the full Grid Archive analysis for `symbols` and write an HTML report.

    Args:
        symbols:      list of TradingView-style symbols (e.g. ["XAUUSD", "NAS100"]).
        progress:     optional callback(step_label: str, fraction: float in 0..1)
                      so a UI can show progress. Prints still happen regardless.
        open_browser: open the finished report in the default browser (CLI uses this).
        upload:       ignored; cloud upload is parked (see parked/README.md).
        data_source:  the EXECUTION feed: "mt5" (your running MT5 terminal, default)
                      or "standard" (yfinance + Twelve Data). Every level, chart and
                      plan uses this feed. With "mt5", Twelve Data spot and yfinance
                      futures are also fetched as context feeds (cross_check.py).
                      If MT5 has no data for a symbol, that symbol falls back to the
                      standard feed and is labelled APPROXIMATE.

    Returns a dict:
        {report_path, analysis, tech_summaries, sentiments, symbols,
         live_setups, mkt_status, r_results, exhaustion_data, external_data,
         snapshot_path, uploaded, signal_scores, data_source}

    Raises RuntimeError if the Anthropic API key isn't configured.
    """
    if not api_key_ok():
        raise RuntimeError(
            "Claude backend not usable: set ANTHROPIC_API_KEY in C:\\TradingAgent\\.env "
            "(https://console.anthropic.com), or use AI_MODE=membership with the Claude Code CLI installed."
        )

    symbols = [s.strip().upper() for s in symbols if s and s.strip()]
    if not symbols:
        raise ValueError("No symbols given to run_pipeline().")

    source = (data_source or DATA_SOURCE or "mt5").strip().lower()
    if source == "mt5":
        try:
            from mt5_data import get_market_data as _mt5_fetch
        except ImportError as e:
            raise RuntimeError(f"MT5 execution feed unavailable ({e}). Install MetaTrader5 or set DATA_SOURCE=standard.")

        def _fetch_market_data(sym):
            raw = _mt5_fetch(sym)
            if raw.get("data_quality") != "none":
                return raw
            # MT5 has nothing for this symbol: use the standard feed, clearly labelled.
            why = raw.get("data_note", "")
            raw = get_market_data_standard(sym)
            raw["execution_fallback"] = True
            raw["data_note"] = ("⚠ APPROXIMATE: MT5 had no data, so these prices are NOT your broker's. "
                                f"{why} {raw.get('data_note', '')}").strip()
            print("[MT5 unavailable, using standard feed] ", end="")
            return raw
        print("  Execution feed: MetaTrader 5 (broker prices)")
        print("  Context feeds : Twelve Data spot + yfinance futures/cash (confirmation only)")
    else:
        source = "standard"
        _fetch_market_data = get_market_data_standard
        print("  Data source  : Standard (yfinance + Twelve Data). Prices may differ from your broker.")

    def _step(label, frac):
        if progress:
            try:
                progress(label, frac)
            except Exception:
                pass

    # ── Market status ────────────────────────────────────────────────────────
    _step("Checking market status", 0.02)
    mkt_status = get_market_status()
    print(f"  {mkt_status['us_equities']['note']}")
    print(f"  Forex : {mkt_status['forex']['note']}")
    print(f"  Active Sessions: {', '.join(mkt_status['sessions'])}\n")

    print(f"\n  Symbols: {', '.join(symbols)}\n")

    # ── Step 2: Market data ──────────────────────────────────────────────────
    print("-" * 60)
    print(f"STEP 2 / 6  --  Fetching market data for {len(symbols)} pairs")
    print("-" * 60)
    tech_summaries = []
    sentiments     = []
    raw_data_map   = {}

    for i, sym in enumerate(symbols, 1):
        _step(f"Fetching market data: {sym} ({i}/{len(symbols)})", 0.05 + 0.30 * (i / len(symbols)))
        print(f"  [{i}/{len(symbols)}] {sym}  ", end="", flush=True)
        yf_sym = tv_to_yf(sym)
        try:
            raw  = _fetch_market_data(sym)
            summ = build_summary(sym, raw)
            sent = get_sentiment(sym, yf_sym)
            tech_summaries.append(summ)
            sentiments.append(sent)
            raw_data_map[sym] = raw
            print(f"price={raw.get('current_price','?')!r}  headline sentiment={sent['label'] or 'n/a'}")
        except Exception as e:
            print(f"ERROR: {e}")

    print()

    # ── Step 2b: R statistical analysis ──────────────────────────────────────
    print("-" * 60)
    print("STEP 2b / 6  --  R statistical analysis (Hurst, GARCH, TTR)")
    print("-" * 60)
    _step("R statistical analysis (Hurst, GARCH, TTR)", 0.40)
    r_results = r_analyze_all(symbols, raw_data_map)

    exhaustion_data = {
        sym: get_exhaustion_confluence(sym, raw_data_map.get(sym, {}))
        for sym in symbols
    }
    print(exhaustion_data)

    # ── Step 2c: Live setup detection ────────────────────────────────────────
    # Watch zones (PENDING/ARMED) are parked for v1 — see parked/watch_zones.py.
    # chart_generator / report_generator / signal_score still accept an optional
    # watch_zones list, so re-enabling is just restoring the detect call here.
    print("-" * 60)
    print("STEP 2c / 6  --  Detecting active setups")
    print("-" * 60)
    _step("Detecting active setups", 0.44)
    live_block = ""
    live_setups = []
    try:
        live_setups = detect_live_setups(raw_data_map, tfs=("1h", "4h", "1d"))
        live_block = format_live_block(live_setups)
        tagged = sum(1 for s in live_setups if s.get("stats"))
        print(f"  Active setups: {len(live_setups)}  ({tagged} with historical edge)")
        logged = log_signals(live_setups)
        print(f"  Signal log: +{logged} new row(s) -> logs/signal_log.csv\n")
    except Exception as e:
        print(f"  Live setup detection skipped: {e}\n")

    # ── Step 2d: Local chart generation ──────────────────────────────────────
    print("-" * 60)
    print(f"STEP 2d / 6  --  Generating local charts ({', '.join(CHART_TIMEFRAMES)})")
    print("-" * 60)
    _step("Generating local charts", 0.48)
    chart_images = generate_charts(raw_data_map, r_results, CHART_TIMEFRAMES)

    # ── Step 2e: Deterministic trend bias + signal scorecard (no AI cost) ────
    _step("Computing trend bias and signal scorecard", 0.57)
    trends = trend_bias_all(raw_data_map)

    # Context feeds vs the execution feed (only meaningful when MT5 is the execution feed).
    cross_checks = {}
    if source == "mt5":
        _step("Cross-checking context feeds", 0.55)
        cross_checks = cross_check_all(raw_data_map, trends)
        for sym, c in cross_checks.items():
            print(f"  {sym:<8} feeds {c['consensus']:<9} {feed_line(c)}")
            for fl in c.get("flags", []):
                print(f"           ⚠ {fl}")

    signal_scores = score_all(tech_summaries, live_setups, exhaustion_data, trends=trends,
                              cross_checks=cross_checks)
    entry_scans = {}
    try:
        entry_scans = entry_scan_all(raw_data_map, trends)
        for sym, sc in entry_scans.items():
            hits = [f"{r['tf']} {r['dir']} {r['pattern']}" for r in sc["rows"] if r["status"] == "ENTRY PRESENT"]
            print(f"  {sym:<8} LTF entries: {', '.join(hits) if hits else 'none right now'}")
    except Exception as e:
        print(f"  Entry scan skipped: {e}")
    for sym, sc in signal_scores.items():
        tr = trends.get(sym, {})
        trend_s = f"{tr['label']} ({tr['score']:+d})" if tr.get("available") else "n/a"
        print(f"  {sym:<8} score={sc['score']:>3}  {sc['label']:<16} trend={trend_s}")
    print()

    # ── Step 3: External data (Finnhub + Alpha Vantage) ──────────────────────
    print("-" * 60)
    print("STEP 3 / 6  --  Fetching Finnhub & Alpha Vantage data")
    print("-" * 60)
    _step("Fetching Finnhub & Alpha Vantage data", 0.60)
    external_data = {}
    try:
        external_data = fetch_all_external_data(symbols)
        print(f"  External data loaded: {len(external_data.get('per_symbol',{}))} symbols enriched\n")
    except Exception as e:
        print(f"  External data error: {e}\n")

    # ── Step 4: Charts → Claude vision ───────────────────────────────────────
    # No Gemini / NotebookLM and no TradingView/Playwright are involved. The local
    # charts go straight to Claude's own vision, and the Grid Archive strategy text
    # (loaded inside analyzer.py) is the only strategy input. No external
    # chart-analysis or browser service is contacted.
    claude_charts = chart_images

    # ── Step 5: Final AI analysis (Claude) ──────────────────────────────────
    print("-" * 60)
    print("STEP 5 / 6  --  Running final analysis with Claude")
    print("-" * 60)
    _step("Running final analysis with Claude", 0.74)

    # What happened to the previous report's plans since it was written (no model call).
    prior_statuses = {}
    try:
        prior_path = latest_snapshot()
        if prior_path:
            prior_statuses = prior_status(load_snapshot(prior_path), raw_data_map, tech_summaries, trends)
            for sym, st in prior_statuses.items():
                print(f"  {sym:<8} last report: {st['label']}")
    except Exception as e:
        print(f"  Previous-report check skipped: {e}")

    # Real account, open positions and last-24h trades from MT5 (read-only).
    positions = {}
    if source == "mt5":
        try:
            positions = account_snapshot(symbols)
            if positions:
                a = positions["account"]
                print(f"  Account      : {a['balance']:.2f} {a['currency']} (idea budget A+ {a['idea_budget']:.2f} / B {a['half_budget']:.2f})")
                if a.get("daily_limit_hit"):
                    print("  !! Daily limit hit: report will be watchlist only")
                for sym, s in positions["per_symbol"].items():
                    print(f"  {sym:<8} open {len(s['open'])}, pending {len(s['pending'])}, "
                          f"closed 24h {sum(c['trades'] for c in s['closed'])}")
        except Exception as e:
            print(f"  Positions skipped: {e}")

    # Past Flip King examples per pair from the local knowledge base (kb/). Never blocks the run.
    kb_block = ""
    try:
        from kb.retrieve import format_context
        blocks = [format_context(s, "15m") for s in symbols]
        kb_block = "\n\n".join(b for b in blocks if "\n" in b)  # skip pairs with no examples
        if kb_block:
            kb_block = ("INSTRUCTION FOR THE FLIP KING EXAMPLES BELOW: compare today's setup to these past trades. "
                        "In each pair card add a 'Flip King match:' line - name the fk_ id that matches (same session "
                        "high/low, True Day Open or daily level) and say whether it supports or contradicts the plan, "
                        "or write 'none'. Do not let them override the method.\n\n" + kb_block)
        print(f"  KB examples  : {sum(b.count(chr(10) + '- [') for b in blocks)} signals for {len(symbols)} pairs")
    except Exception as e:
        print(f"  KB examples skipped: {e}")

    analysis = analyze_all_pairs(
        tech_summaries, sentiments, external_data, mkt_status,
        exhaustion_data=exhaustion_data, chart_images=claude_charts,
        live_block=live_block,
        trend_block=format_trend_block(trends) + "\n" + format_entry_block(entry_scans)
                    + ("\n\n" + format_cross_block(cross_checks) if cross_checks else ""),
        prior_block=(format_positions_block(positions) + "\n\n" if positions else "")
                    + format_prior_block(prior_statuses) + ("\n\n" + kb_block if kb_block else ""),
    )
    print(f"  Analysis complete  ({analysis['output_tokens']} output tokens, model {analysis['model']})")

    # Split the machine-readable PLAN_DATA off the write-up and compare it with the last report.
    analysis["analysis"], analysis["plans"] = parse_plans(analysis["analysis"])
    updates = compare_plans(analysis["plans"], prior_statuses, tech_summaries)
    for u in updates:
        print(f"  {u['symbol']:<8} vs last report: {u['label']}  ({u['note']})")
    print()

    # ── Step 6: Report ───────────────────────────────────────────────────────
    print("-" * 60)
    print("STEP 6 / 6  --  Generating HTML report")
    print("-" * 60)
    _step("Generating HTML report", 0.90)
    report_path = generate_report(
        analysis, tech_summaries, sentiments, external_data, mkt_status, r_results,
        exhaustion_data=exhaustion_data, signal_scores=signal_scores, data_source=source,
        live_setups=live_setups, trends=trends, entry_scans=entry_scans, updates=updates,
        cross_checks=cross_checks, positions=positions,
    )
    print(f"  Saved: {report_path}\n")

    # Save a structured snapshot so this report can be compared later (compare.py)
    snapshot_path = None
    try:
        snapshot_path = save_snapshot(tech_summaries, analysis)
        print(f"  Snapshot saved: {snapshot_path}")
        print("  Compare later with:  python compare.py\n")
    except Exception as e:
        print(f"  Snapshot save failed: {e}\n")

    # Cloud upload is parked for now (parked/cloud_upload.py); reports stay local.
    uploaded = False

    _step("Done", 1.0)

    if open_browser:
        webbrowser.open(f"file:///{report_path.replace(os.sep, '/')}")

    return {
        "report_path":     report_path,
        "analysis":        analysis,
        "tech_summaries":  tech_summaries,
        "sentiments":      sentiments,
        "symbols":         symbols,
        "live_setups":     live_setups,
        "mkt_status":      mkt_status,
        "r_results":       r_results,
        "exhaustion_data": exhaustion_data,
        "external_data":   external_data,
        "snapshot_path":   snapshot_path,
        "uploaded":        uploaded,
        "signal_scores":   signal_scores,
        "trends":          trends,
        "entry_scans":     entry_scans,
        "updates":         updates,
        "data_source":     source,
        "cross_checks":    cross_checks,
        "positions":       positions,
    }
