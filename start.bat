@echo off
rem DepthWizard on Windows: sets itself up the first time, then opens in your browser.
cd /d "%~dp0"

py -3 -c "import sys; sys.exit(sys.version_info < (3, 11))" 2>nul
if errorlevel 1 (
    echo DepthWizard needs Python 3.11 or newer: https://www.python.org/downloads/
    pause
    exit /b 1
)

rem The mark is written last, so a setup that was interrupted is done again.
fc /b requirements.txt .venv\installed.txt >nul 2>nul
if errorlevel 1 (
    echo Setting up, once. This downloads about 1 GB...
    py -3 -m venv .venv || goto failed
    .venv\Scripts\python -m pip install --quiet --disable-pip-version-check -r requirements.txt || goto failed
    copy /y requirements.txt .venv\installed.txt >nul
)
.venv\Scripts\python -m scripts.app %*
pause
exit /b

:failed
echo The setup did not finish. Check your internet connection and start again.
pause
exit /b 1
