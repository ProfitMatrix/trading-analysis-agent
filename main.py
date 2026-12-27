"""
The Grid Archive Pro Tier — Trading Agent
Run: python main.py            (interactive — pick pairs)
     python main.py XAUUSD NAS100 EURUSD   (run specific pairs)
"""
import sys
import os
from datetime import datetime

# The Windows scheduled-task run redirects stdout to a log file, which Python
# opens with the legacy console code page (cp1252) instead of UTF-8 — any
# printed character outside that page (e.g. "→") crashes main() before step 1
# ever runs. Force UTF-8 with a safe fallback so console output never kills
# the pipeline on start.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="backslashreplace")

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    LOCAL_CHARTS_ENABLED, CHART_TIMEFRAMES, DEFAULT_SYMBOLS, DATA_SOURCE,
)
from pipeline import run_pipeline, api_key_ok
from analyzer import prompt_ai_mode
import config


BANNER = """
============================================================
  THE GRID ARCHIVE PRO TIER -- TRADING AGENT
  Multi-TF Analysis | R Stats | Local Charts | Claude
============================================================
"""


def _check_api_key():
    if not api_key_ok():
        print("\n  ERROR: No ANTHROPIC_API_KEY set.")
        print("  1. Go to https://console.anthropic.com and create a key.")
        print("  2. Open C:\\TradingAgent\\.env and set ANTHROPIC_API_KEY=<your key>.")
        print("  3. Save and rerun -- or rerun and pick the Claude membership backend instead.\n")
        sys.exit(1)


def _select_symbols() -> list:
    cli_syms = [a.strip().upper() for a in sys.argv[1:] if a.strip()]
    if cli_syms:
        return cli_syms

    print("  Default list: " + ", ".join(DEFAULT_SYMBOLS))
    print("  Choose:  [Enter] = default list   |   one pair (e.g. XAUUSD)   |   a list (e.g. XAUUSD NAS100 EURUSD)")
    try:
        raw = input("  Pairs > ").strip()
    except EOFError:
        raw = ""  # non-interactive (e.g. launched by the backend) → use default
    return [s.upper() for s in raw.replace(",", " ").split()] if raw else list(DEFAULT_SYMBOLS)


def _select_data_source() -> str:
    print(f"  Default source: {DATA_SOURCE}")
    print("  Choose:  [Enter] = default   |   'mt5' (broker prices + context feeds)   |   'standard' (yfinance + Twelve Data only)")
    try:
        raw = input("  Source > ").strip().lower()
    except EOFError:
        raw = ""  # non-interactive (e.g. launched by the backend) → use default
    return raw if raw in ("standard", "mt5") else DATA_SOURCE


def main():
    print(BANNER)
    mode = prompt_ai_mode()
    if mode == "api":
        _check_api_key()

    print(f"  Started      : {datetime.now().strftime('%A %B %d, %Y  %I:%M %p')}")
    print(f"  Charts       : {'LOCAL — ' + ', '.join(CHART_TIMEFRAMES) if LOCAL_CHARTS_ENABLED else 'OFF'}")
    print(f"  Claude       : {'membership (Claude Code login)' if config.AI_MODE == 'membership' else 'API credits'}")
    print(f"  Strategy     : Grid Archive KB (local text) → Claude\n")

    # ── Step 1: Pairs (prompt-driven — no browser) ───────────────────────────
    print("-" * 60)
    print("STEP 1 / 6  --  Selecting pairs")
    print("-" * 60)
    symbols = _select_symbols()

    print("-" * 60)
    print("STEP 1b -- Selecting data source")
    print("-" * 60)
    data_source = _select_data_source()

    result = run_pipeline(symbols, open_browser=True, data_source=data_source)

    print("============================================================")
    print("  DONE!  Report opened in your browser.")
    print(f"  {result['report_path']}")
    print("============================================================\n")


if __name__ == "__main__":
    main()
