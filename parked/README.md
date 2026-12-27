# Parked for v1

Cut from the v1 product path (report-only). Nothing in the live pipeline or
dashboard imports these; they're kept here so the work isn't lost.

| File | What it was | Why parked |
|---|---|---|
| `telegram_notify.py` | Push alert when a signal score crossed a threshold | Distribution add-on, not core analysis |
| `beehiiv_notify.py` | Drafted a newsletter post from high scores | Distribution add-on, not core analysis |
| `watch_zones.py` | Pre-trigger PENDING/ARMED zone watcher | Overlaps the report's primary/alternate setups |
| `trade_journal.py` | MT5 trade-history coaching (was a dashboard mode) | Superseded on 2026-11-17 by `journal.py` at the root (scale-in grouping, risk vs balance, trades vs report bias) |
| `run_strategy_finder.bat`, `create_strategy_finder_shortcut.vbs` | Desktop launcher straight into Strategy Discovery | Discovery stays a research tool inside the dashboard, not a user-facing button |
| `cloud_upload.py`, `report_workflow.yml` | Pushed each report to the GEO cloud backend; GitHub Action ran the report on a Linux runner every Monday | Local-only until the report is perfected. The cloud runner can't reach MT5, which is now the execution feed |

To bring one back, move it to the repo root and re-wire it:

- **watch_zones**: `chart_generator.generate_charts`, `report_generator.generate_report`,
  `signal_score.score_all` and the dashboard's `_render_signals` still accept an
  optional `watch_zones` list. Restore the `detect_watch_zones(...)` call in
  `pipeline.py` step 2c and pass the result through.
- **telegram / beehiiv**: re-add their config + `.env.example` + workflow secrets,
  and call them after the signal scorecard in `pipeline.py`.
- **trade_journal**: re-add the "Trade Journal" dashboard mode.

- **cloud**: move `cloud_upload.py` back to the root and `report_workflow.yml` to `.github/workflows/report.yml`, then restore the upload block after the snapshot save in `pipeline.py` and `compare.py`. The workflow would need `DATA_SOURCE=standard` because MT5 only runs on Windows with the terminal open.
