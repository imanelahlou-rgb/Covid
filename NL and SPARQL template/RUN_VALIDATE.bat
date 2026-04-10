@echo off
cd /d "%~dp0"

echo.
echo Running KGQA strict validator...
echo Input:  improved_kgqa_dataset.jsonl
echo Output: validated.jsonl (valid only)
echo Rejected: rejected.jsonl
echo.

if not exist "improved_kgqa_dataset.jsonl" (
    echo ERROR: improved_kgqa_dataset.jsonl not found in this folder.
    echo Make sure you run this from: "NL and SPARQL template"
    echo Current folder: %CD%
    echo.
    pause
    exit /b 1
)

python "%~dp0validate_kgqa_strict.py" improved_kgqa_dataset.jsonl -o validated.jsonl --valid-only --rejected rejected.jsonl

if errorlevel 1 (
    echo.
    echo Validation failed. Check the error above.
    pause
    exit /b 1
)

echo.
echo Done. Valid entries: validated.jsonl
echo Rejected entries: rejected.jsonl
echo.
pause
