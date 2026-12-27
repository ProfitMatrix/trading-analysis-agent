@echo off
REM Grid Archive Trading Agent - daily scheduled run.
REM Feeds a blank line to main.py's pair prompt so it uses the default watchlist
REM non-interactively, and appends all output to logs\daily_run.log.
cd /d C:\TradingAgent
if not exist logs mkdir logs
echo [%date% %time%] daily run start >> C:\TradingAgent\logs\daily_run.log
echo. | C:\Python314\python.exe main.py >> C:\TradingAgent\logs\daily_run.log 2>&1
set MAIN_EXIT=%ERRORLEVEL%
echo [%date% %time%] cloud sync >> C:\TradingAgent\logs\daily_run.log
C:\Python314\python.exe "C:\trading-agent\upload_reports.py" >> C:\TradingAgent\logs\daily_run.log 2>&1
echo [%date% %time%] daily run end (exit %MAIN_EXIT%) >> C:\TradingAgent\logs\daily_run.log
