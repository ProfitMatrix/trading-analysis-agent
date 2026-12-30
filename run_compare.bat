@echo off
echo.
echo  ============================================================
echo   TRADING AGENT — REPORT COMPARISON
echo   (compares the most-recent report vs fresh market data)
echo  ============================================================
echo.
cd /d "C:\TradingAgent"
python compare.py
echo.
pause
