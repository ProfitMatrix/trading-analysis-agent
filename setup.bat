@echo off
echo.
echo  ============================================================
echo   THE GRID ARCHIVE PRO TIER — FIRST-TIME SETUP
echo  ============================================================
echo.

python --version
if errorlevel 1 (
    echo  ERROR: Python not found. Install from python.org first.
    pause & exit /b 1
)

echo.
echo  Installing Python packages...
pip install -r "%~dp0requirements.txt"
if errorlevel 1 (
    echo  ERROR: Package install failed. Check internet connection.
    pause & exit /b 1
)

echo.
echo  Creating folders...
if not exist "C:\TradingAgent\reports"              mkdir "C:\TradingAgent\reports"

echo.
echo  ============================================================
echo   SETUP COMPLETE!
echo.
echo   NEXT STEP:
echo   1. Copy  C:\TradingAgent\.env.example  to  C:\TradingAgent\.env
echo   2. Set ANTHROPIC_API_KEY in .env
echo   3. Save the file
echo   4. Double-click  run.bat  to start the agent
echo  ============================================================
echo.
pause
