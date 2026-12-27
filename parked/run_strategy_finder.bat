@echo off
echo.
echo  ============================================================
echo   THE GRID ARCHIVE PRO TIER - STRATEGY FINDER
echo  ============================================================
echo.
echo  This opens the Trading Agent dashboard directly to:
echo    Strategy Discovery / XAUUSD
echo.
echo  Before running discovery:
echo    1. Open MetaTrader 5
echo    2. Log in to your broker
echo    3. Make sure XAUUSD is visible in Market Watch
echo.
cd /d "C:\TradingAgent"
start "" "http://localhost:8501/?mode=Strategy%%20Discovery&symbols=XAUUSD"
python -m streamlit run dashboard.py --server.port 8501 --server.headless false
echo.
pause
