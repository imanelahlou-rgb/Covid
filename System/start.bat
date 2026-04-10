@echo off
setlocal
cd /d "%~dp0"
if exist "venv_kgqa\Scripts\activate.bat" (
    call "venv_kgqa\Scripts\activate.bat"
)
endlocal
cmd /k