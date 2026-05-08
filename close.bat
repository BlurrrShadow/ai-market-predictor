@echo off
echo Stopping Predox AI Market Predictor...

echo Terminating Python processes (Backend, Training, Scripts)...
taskkill /F /IM python.exe /T >nul 2>&1

echo Terminating Node processes (Frontend Dev Server)...
taskkill /F /IM node.exe /T >nul 2>&1

echo Terminating Uvicorn...
taskkill /F /IM uvicorn.exe /T >nul 2>&1

echo Cleanup complete. All Predox services and background training have been stopped.
pause
