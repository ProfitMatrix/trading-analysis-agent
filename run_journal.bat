@echo off
echo.
echo  ============================================================
echo   TRADING JOURNAL - critique of your MT5 trades
echo   (usage: run_journal.bat [days], default 30)
echo  ============================================================
echo.
cd /d "C:\TradingAgent"
python journal.py %1
echo.
pause
