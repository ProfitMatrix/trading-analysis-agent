@echo off
echo.
echo  ============================================================
echo   CONTENT KIT - video scripts + captions from the latest report
echo   (run_content.bat = bias   ^|   run_content.bat recap   ^|   add --my-trades to show your results)
echo  ============================================================
echo.
cd /d "C:\TradingAgent"
python content.py %*
echo.
pause
