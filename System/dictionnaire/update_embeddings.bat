@echo off
setlocal

echo Starting embedding update...

rem Project root: parent of the "System" folder (so System\dictionnaire\... paths resolve)
cd /d "%~dp0..\.."
if not exist "System\dictionnaire\build_embeddings.py" (
    echo ERROR: Could not find System\dictionnaire\build_embeddings.py
    echo Current directory: %CD%
    goto :end
)

where python >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python was not found on PATH. Install Python or add it to PATH.
    goto :end
)

python "System\dictionnaire\build_embeddings.py"
if errorlevel 1 (
    echo ERROR: build_embeddings.py exited with an error.
)

:end
echo Embedding update finished.
pause
endlocal
