@echo off
rem DepthWizard on Windows: sets itself up the first time, then opens in your browser.
cd /d "%~dp0"

rem Newer ones than 3.14 are too new: some of the libraries are not made for them yet.
set PYTHON=
for %%V in (3.13 3.12 3.11 3.14) do (
    if not defined PYTHON (py -%%V -c "" >nul 2>nul && set "PYTHON=py -%%V")
)
if not defined PYTHON (
    python -c "import sys; sys.exit(not (3, 11) <= sys.version_info < (3, 15))" >nul 2>nul && set PYTHON=python
)
if not defined PYTHON (
    echo DepthWizard needs Python 3.11 to 3.14, best is 3.13. A newer one is not enough,
    echo but may stay installed beside it: https://www.python.org/downloads/
    pause
    exit /b 1
)

rem The mark is written last, so a setup that was interrupted is done again.
fc /b requirements.txt .venv\installed.txt >nul 2>nul
if errorlevel 1 (
    echo Setting up, once. This downloads about 1 GB...
    %PYTHON% -m venv .venv || goto failed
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
