@echo off
echo.
echo  ============================================================
echo   THE GRID ARCHIVE PRO TIER — TRADING AGENT
echo  ============================================================
echo.
cd /d "C:\TradingAgent"
python main.py
echo.
echo  Syncing latest report to the cloud dashboard...
python "C:\trading-agent\upload_reports.py"
echo.
pause
