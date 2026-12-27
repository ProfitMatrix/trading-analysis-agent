"""
Report comparison — diff a prior snapshot against fresh market data and produce
plan adjustments (what played out vs expected, what worked/didn't, what's still
developing, new opportunities).

Usage:
  python compare.py                  # compare the most-recent snapshot vs fresh data
  python compare.py <snapshot.json>  # compare a selected snapshot
  python compare.py --list           # list available snapshots
  python compare.py --dry            # build the comparison without calling Claude (no cost)
"""
import os
import sys
import json
import html as _html
import webbrowser
from datetime import datetime

from config import CLAUDE_MODEL_COMPARE, REPORTS_DIR
from market_data import get_market_data, build_summary
from report_store import latest_snapshot, load_snapshot, list_snapshots


def _fresh_state(symbols: list[str]) -> dict:
    out = {}
    for sym in symbols:
        print(f"    fetching {sym} ...", flush=True)
        try:
            summ = build_summary(sym, get_market_data(sym))
            tfs = summ.get("timeframes", {})
            out[sym] = {
                "price":        summ.get("current_price"),
                "price_source": summ.get("current_price_source"),
                "divergence":   summ.get("divergence"),
                "signals": {
                    tf: {k: tfs[tf].get(k) for k in ("close", "change_pct", "rsi", "ema_trend", "adx", "support", "resistance") if k in tfs[tf]}
                    for tf in ("1d", "4h", "1h") if tf in tfs
                },
            }
        except Exception as e:
            out[sym] = {"error": str(e)}
    return out


def _prompt(prior: dict, fresh: dict) -> str:
    return (
        "You are a senior trading analyst. Compare a PRIOR report's plan and expectations "
        "against CURRENT market data, and tell me what played out.\n\n"
        f"=== PRIOR REPORT ({prior.get('created')}) ===\n"
        f"Plan / expectations:\n{prior.get('plan', '')}\n\n"
        f"Prior per-symbol state:\n{json.dumps(prior.get('per_symbol', {}), indent=2, default=str)}\n\n"
        f"=== CURRENT DATA ({datetime.now().strftime('%Y-%m-%d %H:%M')}) ===\n"
        f"{json.dumps(fresh, indent=2, default=str)}\n\n"
        "For EACH pair, in clean markdown:\n"
        "- **Expected vs actual** — did price move toward the prior plan's bias/levels?\n"
        "- **Worked / didn't / still playing out** — be specific with price levels.\n"
        "- **New or better opportunity** that has appeared since the prior report.\n"
        "- **Adjusted plan** (entry / stop / targets) if warranted.\n"
        "Finish with a short **portfolio summary**: biggest changes and the single highest-conviction adjustment now."
    )


def _write_html(md: str, prior: dict, prior_path: str) -> str:
    ts = datetime.now()
    body = _html.escape(md)
    out = os.path.join(REPORTS_DIR, f"comparison_{ts.strftime('%Y%m%d_%H%M%S')}.html")
    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Report Comparison</title>
<style>
  body {{ background:#0b0b0d; color:#e8e8e8; font-family:'Segoe UI',system-ui,sans-serif; max-width:920px; margin:0 auto; padding:32px; }}
  h1 {{ color:#FFc83c; margin:0 0 4px; }}
  .meta {{ color:#888; font-size:13px; margin-bottom:24px; border-bottom:1px solid #222; padding-bottom:16px; }}
  pre {{ white-space:pre-wrap; line-height:1.65; font-family:inherit; font-size:15px; }}
</style></head>
<body>
  <h1>⚖️ Report Comparison &amp; Plan Adjustments</h1>
  <div class="meta">Prior: {prior.get('created')} ({os.path.basename(prior_path)}) ·
    Generated: {ts.strftime('%Y-%m-%d %H:%M')} · Pairs: {', '.join(prior.get('symbols', []))}</div>
  <pre>{body}</pre>
</body></html>"""
    with open(out, "w", encoding="utf-8") as f:
        f.write(doc)
    return out


def run(prior_path: str | None = None, dry: bool = False, open_browser: bool = True) -> str | None:
    prior_path = prior_path or latest_snapshot()
    if not prior_path or not os.path.exists(prior_path):
        print("No prior snapshot found. Run `python main.py` once to create one.")
        return

    prior = load_snapshot(prior_path)
    symbols = prior.get("symbols", [])
    print(f"Comparing against: {os.path.basename(prior_path)}  ({prior.get('created')})")
    print(f"Symbols: {', '.join(symbols)}")
    print("Fetching fresh market data...")
    fresh = _fresh_state(symbols)

    prompt = _prompt(prior, fresh)
    if dry:
        print(f"\n[DRY RUN] prompt built — {len(prompt):,} chars over {len(symbols)} symbols. No Claude call made.")
        for s in symbols:
            f = fresh.get(s, {})
            print(f"  {s}: now {f.get('price')} ({f.get('price_source')})")
        return

    print("Asking Claude for the comparison...")
    from analyzer import prompt_ai_mode, generate
    prompt_ai_mode()
    md = generate(prompt, [], CLAUDE_MODEL_COMPARE, 4000)[0]
    out = _write_html(md, prior, prior_path)
    print(f"Saved: {out}")
    if open_browser:
        webbrowser.open(f"file:///{out.replace(os.sep, '/')}")
    return out


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--list" in args:
        for s in list_snapshots():
            print(s)
        sys.exit(0)
    dry = "--dry" in args
    path = next((a for a in args if not a.startswith("--")), None)
    run(path, dry=dry)
