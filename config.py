import os

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass  # dotenv optional; env vars still work without it

# ============================================================
#  API KEYS — loaded from .env (never hardcode keys here).
#  Copy .env.example to .env and fill in your values.
#  Anthropic: https://console.anthropic.com
# ============================================================
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

# How Claude is reached:
#   "api"        = ANTHROPIC_API_KEY (billed to API credits)
#   "membership" = your personal Claude plan via the Claude Code CLI (`claude -p`).
# main.py / compare.py ask at startup; AI_MODE in .env sets the default and is
# what unattended runs (scheduled task, backend) use.
AI_MODE = os.environ.get("AI_MODE", "api").strip().lower()

# NOTE: the retired TradingView/NotebookLM/Playwright paths and the Gemini/OpenAI
# fallbacks were removed. Claude is the only model provider.

# ============================================================
#  Paths
# ============================================================
BASE_DIR        = os.environ.get("BASE_DIR") or os.path.dirname(os.path.abspath(__file__))
REPORTS_DIR     = os.path.join(BASE_DIR, "reports")

# ============================================================
#  External Data APIs  (loaded from .env)
# ============================================================
FINNHUB_KEY       = os.environ.get("FINNHUB_KEY", "")
ALPHA_VANTAGE_KEY = os.environ.get("ALPHA_VANTAGE_KEY", "")
TWELVE_DATA_KEY   = os.environ.get("TWELVE_DATA_KEY", "")

# ============================================================
#  Execution feed: the ONE source every level, chart and plan is built from.
#  "mt5"      = your running MetaTrader 5 terminal (default) — your broker's own
#               prices. Twelve Data spot + yfinance futures are also pulled as
#               CONTEXT feeds (cross_check.py) to confirm trend and add real
#               volume, but their prices never become levels.
#  "standard" = yfinance + Twelve Data as the execution feed (no MT5 needed;
#               prices can differ from your broker, e.g. gold futures vs spot).
#  Finnhub / Alpha Vantage news & sentiment enrichment run either way.
# ============================================================
DATA_SOURCE = os.environ.get("DATA_SOURCE", "mt5").strip().lower()

# Idea budget (strategy/03 section IX): the most one trade idea (all its legs) may lose,
# as % of Monday's balance. A+ = full budget, B = half. NAS100 and US30 under NAS_FULL_BALANCE
# use NAS_SMALL_PCT instead, because their minimum size is 1 lot = $1/point (section X).
IDEA_BUDGET_PCT  = float(os.environ.get("IDEA_BUDGET_PCT", "5.0"))
NAS_SMALL_PCT    = float(os.environ.get("NAS_SMALL_PCT", "10.0"))
NAS_FULL_BALANCE = float(os.environ.get("NAS_FULL_BALANCE", "500"))
GOLD_LEG_PER_BALANCE = float(os.environ.get("GOLD_LEG_PER_BALANCE", "250"))  # 0.01 lot per $250

# Broker-specific symbol names — only used when DATA_SOURCE="mt5" and your
# broker's Market Watch doesn't use the plain TradingView-style name (e.g.
# Coinexx lists the Nasdaq as "NASUSD" instead of "NAS100"). Edit these to
# match your own broker; anything not listed here is tried as-is.
MT5_SYMBOL_MAP = {
    "NAS100": "NASUSD",
    "US30":   "U30USD",
    "US500":  "SPXUSD",
    "UK100":  "100GBP",
    "GER40":  "D30EUR",
}

# ============================================================
#  Default pairs (used when none are passed on the CLI / prompt).
#  Run any pairs with:  python main.py XAUUSD NAS100 EURUSD
# ============================================================
DEFAULT_SYMBOLS = [
    "XAUUSD", "NAS100", "US30", "EURUSD", "GBPUSD", "USDJPY", "BTCUSD", "ETHUSD",
]

# ============================================================
#  Claude models, one per step. Everything except the final review is plain code
#  (trend bias, entry scan, scorecard, prior-report tracking), so only two steps
#  use a model at all:
#    final review + report -> Opus 5.5 (the one judgment-heavy step)
#    compare.py            -> Sonnet 5.5 (a diff of two reports; Opus is overkill)
#  Override with FINAL_MODEL / COMPARE_MODEL in .env.
# ============================================================
CLAUDE_MODEL_FINAL   = os.environ.get("FINAL_MODEL", "claude-opus-5-5")
CLAUDE_MODEL_COMPARE = os.environ.get("COMPARE_MODEL", "claude-sonnet-5-5")

# ============================================================
#  Local chart generation (sent directly to Claude vision)
#  Charts are generated from raw market data — no browser needed.
# ============================================================
LOCAL_CHARTS_ENABLED = True
CHART_TIMEFRAMES     = ["1h", "4h", "1d"]   # any of: 1m 5m 15m 1h 4h 1d 1wk
CLAUDE_CHART_TFS     = ["4h"]               # which of those are actually sent to Claude (images cost tokens)

# ============================================================
#  Timeframes fetched per pair
# ============================================================
TIMEFRAME_CONFIG = {
    "1m":  {"interval": "1m",  "period": "5d"},
    "5m":  {"interval": "5m",  "period": "60d"},
    "15m": {"interval": "15m", "period": "60d"},
    "1h":  {"interval": "1h",  "period": "2y"},
    "4h":  {"interval": "1h",  "period": "2y"},   # resampled from 1h
    "1d":  {"interval": "1d",  "period": "5y"},
    "1wk": {"interval": "1wk", "period": "10y"},
}

# ============================================================
#  Strategy discovery product defaults
# ============================================================
DISCOVERY_SYMBOLS = ["XAUUSD", "NAS100"]
DISCOVERY_CONTEXT_TFS = ["1h", "4h", "1d"]
DISCOVERY_ENTRY_TF = "15m"
DISCOVERY_CANDIDATE_CONDITIONS = 3
DISCOVERY_MAX_HOLD_BARS = {"15m": 32, "1h": 72, "4h": 40, "1d": 25}
DISCOVERY_STOP_ATR_MULT = 2.0
DISCOVERY_MIN_STRUCTURAL_RR = 1.5
DISCOVERY_PRIMARY_RISK_PCT = 1.0
DISCOVERY_ALTERNATE_RISK_PCT = 0.5
DISCOVERY_SCHEDULE_NOTE = "Manual scans; full discovery review Monday and Thursday at 8pm Central."

# Golden-standard validation thresholds. Keep these centralized so every
# discovery/validation path uses the same standard.
DISCOVERY_MIN_TRADES = 20
DISCOVERY_OOS_MIN_WINRATE = 0.55
DISCOVERY_WALK_FORWARD_MIN_PASS = 0.60
DISCOVERY_PERMUTATION_MAX_PVALUE = 0.05
DISCOVERY_DEFLATED_SHARPE_MIN = 0.80
