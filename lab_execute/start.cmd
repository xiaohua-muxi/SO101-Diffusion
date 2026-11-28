@echo off
setlocal
set "PYTHONUTF8=1"
set "PYTHONIOENCODING=utf-8"
chcp 65001 >nul
set "DIFFUSION_PY=%USERPROFILE%\miniforge3\envs\lerobot-train\python.exe"
if not exist "%DIFFUSION_PY%" (
    echo Python not found: "%DIFFUSION_PY%"
    pause
    exit /b 1
)
if /i "%~1"=="--check" (
    echo Checking DIFFUSION checkpoint 10000. This launcher does not run ACT.
    "%DIFFUSION_PY%" -B "%~dp0diffusion_lab.py" verify --checkpoint 10000
) else (
    echo Starting DIFFUSION checkpoint 10000. This launcher does not run ACT.
    "%DIFFUSION_PY%" -B "%~dp0diffusion_lab.py" menu --checkpoint 10000
)
set "DIFFUSION_RESULT=%ERRORLEVEL%"
if not "%DIFFUSION_RESULT%"=="0" pause
exit /b %DIFFUSION_RESULT%
