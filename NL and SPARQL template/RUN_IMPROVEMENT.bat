@echo off
cd /d "%~dp0"

REM ================================
REM    Definis OPENAI_API_KEY avant de lancer (Variables d'environnement Windows)
REM    Exemple PowerShell: $env:OPENAI_API_KEY = "ta-cle"
REM ================================

REM Vérification que la clé est bien définie
if not defined OPENAI_API_KEY (
    echo ERROR: OPENAI_API_KEY is not set.
    pause
    exit /b 1
)

echo.
echo OPENAI_API_KEY detected.
echo Running improvement pipeline...
echo.

python "%~dp0improvement_pipeline.py" -i "kgqa_dataset.jsonl" %*

if errorlevel 1 (
    echo.
    echo Script failed. Check the error message above.
) else (
    echo.
    echo Done. Check improved_kgqa_dataset.jsonl
)

echo.
pause