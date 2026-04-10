@echo off
setlocal EnableExtensions

rem Repo root: parent of System (this file lives in System\dictionnaire)
cd /d "%~dp0..\.."

set "KG_PATH=Application/ontology/covid_inferred.ttl"
set "LOUVAIN_OUT=kg_enrichment/louvain_centrality_cache.json"

echo [INFO] Rebuilding Louvain structural cache only.

echo [CHECK] Verifying KG input...
if not exist "%KG_PATH%" (
    echo [ERROR] KG file not found: %KG_PATH%
    exit /b 1
)

echo [STEP 1/2] Running full Louvain rebuild...
echo [CMD] python -m kg_enrichment.build_louvain_cache --kg-path "%KG_PATH%" --output-path "%LOUVAIN_OUT%" --graph-format turtle
python -m kg_enrichment.build_louvain_cache --kg-path "%KG_PATH%" --output-path "%LOUVAIN_OUT%" --graph-format turtle
if errorlevel 1 (
    echo [ERROR] Louvain rebuild command failed.
    exit /b 1
)
if not exist "%LOUVAIN_OUT%" (
    echo [ERROR] Louvain output file missing: %LOUVAIN_OUT%
    exit /b 1
)

echo [STEP 2/2] Verifying output summary...
python -c "import json; p=r'%LOUVAIN_OUT%'; d=json.load(open(p,'r',encoding='utf-8')); print('[VERIFY] Louvain entries:', len(d) if hasattr(d,'__len__') else 'n/a')"
if errorlevel 1 (
    echo [ERROR] Louvain verification summary failed.
    exit /b 1
)

echo [SUCCESS] Louvain structural cache rebuild completed.
echo [OUTPUT] %LOUVAIN_OUT%

exit /b 0
