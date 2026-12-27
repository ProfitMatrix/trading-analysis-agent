# Trading Agent

A Python and R pipeline that pulls market data, runs technical and statistical
analysis, backtests price-action setups with honest validation, and writes a
daily trade-planning report. Built and used daily for gold (XAUUSD) and index
CFDs (NAS100, US30).

The focus is on **data quality and statistical honesty**: every number the
report shows comes from deterministic code, and the AI layer only writes the
narrative on top of those numbers.

## What it does

- **Ingests market data** from a MetaTrader 5 terminal (execution feed), with
  Twelve Data and yfinance as cross-check feeds, plus Finnhub and Alpha Vantage
  for news, sentiment and the economic calendar.
- **Computes indicators in R** (`r_analysis.R`, called from Python): Wilder RSI,
  MACD, Bollinger/Keltner squeeze, ADX, a Hurst exponent for trending vs.
  mean-reverting regimes, and a GARCH volatility forecast (`rugarch`).
- **Detects structure point-in-time** (`structure.py`): support/resistance zones
  and trigger candles computed only from bars at or before the current bar, so
  the backtester can't look ahead.
- **Backtests in R-multiples** (`backtester.py`): win rate with Wilson 95%
  confidence intervals, expectancy, profit factor, MAE/MFE, and
  regime/session/volatility breakdowns.
- **Validates before trusting** (`discover.py`): candidate patterns must pass
  out-of-sample testing, 5-window walk-forward, a permutation test and a
  deflated Sharpe ratio before they can influence a suggestion.
- **Scores signals deterministically** (`signal_score.py`): one 0-100 score from
  timeframe alignment, backtested edge and exhaustion warnings. Same inputs,
  same score.
- **Tracks plans and results** (`plan_tracker.py`, `report_store.py`,
  `compare.py`): each report saves a JSON snapshot, and the next run replays
  price since then to grade the previous plan by rule.
- **Journals real trades** (`journal.py`): rebuilds round-trip trades from the
  broker's deal history (scale-ins grouped) and computes performance stats.
- **Writes the report** (`report_generator.py`): an HTML briefing with charts
  (`mplfinance`), indicator tables and linked news. Claude writes the plan text
  from the computed data.
- **Dashboard** (`dashboard.py`): a Streamlit UI over the same functions, for
  manual scans, backtests and discovery runs.
- **Knowledge base pipeline** (`kb/`): resumable video transcription, image
  tagging with the Message Batches API, and a local Chroma vector store for
  retrieval.

## Stack

Python (pandas, NumPy, Streamlit, mplfinance, MetaTrader5), R (TTR, rugarch,
pracma), Chroma, Anthropic API, REST data APIs (Twelve Data, Finnhub,
Alpha Vantage).

## Project layout

| Area | Files |
|---|---|
| Entry points | `main.py` (CLI), `dashboard.py` (Streamlit), `pipeline.py` |
| Data | `mt5_data.py`, `market_data.py`, `twelvedata.py`, `external_data.py`, `cross_check.py` |
| Analysis | `r_analysis.R`, `r_analyzer.py`, `structure.py`, `trend_bias.py`, `conditions.py`, `exhaustion.R` |
| Research | `backtester.py`, `discover.py`, `experiments.py`, `live_setups.py`, `signal_score.py` |
| Reporting | `report_generator.py`, `report_store.py`, `plan_tracker.py`, `compare.py`, `chart_generator.py` |
| Account | `positions.py`, `journal.py` |
| Docs | `docs/METRICS_AND_LEVERAGE.md` explains every backtest metric and how to act on it |

## Run it

```bash
pip install -r requirements.txt
cp .env.example .env      # then add your own API keys
python main.py XAUUSD NAS100
streamlit run dashboard.py
```

R with the `TTR`, `rugarch`, `pracma` and `jsonlite` packages is needed for the
R indicators. MetaTrader 5 is optional (Windows only); set `DATA_SOURCE=standard`
to run on Twelve Data and yfinance instead.

## Not included in this copy

The strategy rule documents in `strategy/`, the backtest result files
(`backtest_playbook*.json`, `discovered.json`) and the knowledge-base data are
kept private. The code that produces them is all here.

## Secrets

All API keys are read from environment variables (`.env`, which is gitignored).
See `.env.example` for the full list. No keys are stored in this repository.

## Disclaimer

This is a research and decision-support tool, not financial advice. Backtested
results describe historical samples and do not guarantee future performance.
