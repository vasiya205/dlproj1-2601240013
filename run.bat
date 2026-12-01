@echo off
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    echo Creating Python environment...
    py -3.11 -m venv .venv
    if errorlevel 1 goto error
)

if not exist ".venv\installed.flag" (
    echo Installing required packages...
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto error
    echo Done > ".venv\installed.flag"
)

echo Starting Django application...
start "" cmd /c "timeout /t 4 /nobreak >nul && start http://127.0.0.1:8000/"
".venv\Scripts\python.exe" manage.py runserver
pause
exit /b

:error
echo Setup failed. Check Python 3.11 and internet connection.
pause