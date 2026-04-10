@echo off
setlocal EnableExtensions

rem Repo root: parent of System (this file lives in System\dictionnaire)
cd /d "%~dp0..\.."

set "KG_PATH=Application/ontology/covid_inferred.ttl"
set "SYNC_DIR=outputs/dictionary_sync_refresh"
set "PREV_BASE=%SYNC_DIR%/base_dictionary.jsonl"
set "PREV_LLM=%SYNC_DIR%/llm_enrichment.jsonl"
set "MERGED_OUT=%SYNC_DIR%/merged_dictionary.jsonl"
set "SYNC_REPORT=%SYNC_DIR%/sync_report.json"

set "RUNTIME_ENRICHED=kg_enrichment/kg_enriched.jsonl"
set "RUNTIME_NORMALIZED=kg_enrichment/kg_normalized.jsonl"
set "RUNTIME_SCHEMA_NORMALIZED=schema_retrieval/kg_enrichment/kg_normalized.jsonl"

echo [INFO] Intelligent dictionary update (incremental sync + publish).

echo [CHECK] Verifying KG input...
if not exist "%KG_PATH%" (
    echo [ERROR] KG file not found: %KG_PATH%
    exit /b 1
)

echo [STEP 1/4] Running intelligent signature/fingerprint-based sync...
echo [CMD] python -m dictionary_sync.sync_dictionary --kg "%KG_PATH%" --previous-base "%PREV_BASE%" --previous-llm "%PREV_LLM%" --output-dir "%SYNC_DIR%" --mode incremental --remove-policy deprecate
python -m dictionary_sync.sync_dictionary --kg "%KG_PATH%" --previous-base "%PREV_BASE%" --previous-llm "%PREV_LLM%" --output-dir "%SYNC_DIR%" --mode incremental --remove-policy deprecate
if errorlevel 1 (
    echo [ERROR] Step 1 failed: intelligent sync command returned non-zero.
    exit /b 1
)
if not exist "%MERGED_OUT%" (
    echo [ERROR] Step 1 failed: missing merged dictionary artifact: %MERGED_OUT%
    exit /b 1
)
if not exist "%SYNC_REPORT%" (
    echo [ERROR] Step 1 failed: missing sync report artifact: %SYNC_REPORT%
    exit /b 1
)

echo [STEP 2/4] Publishing merged runtime enriched dictionary...
copy /Y "%MERGED_OUT%" "%RUNTIME_ENRICHED%" >nul
if errorlevel 1 (
    echo [ERROR] Step 2 failed: could not publish runtime enriched dictionary.
    exit /b 1
)
if not exist "%RUNTIME_ENRICHED%" (
    echo [ERROR] Step 2 failed: runtime enriched dictionary missing: %RUNTIME_ENRICHED%
    exit /b 1
)

echo [STEP 3/4] Rebuilding normalized dictionary using existing normalizer...
echo [CMD] python -m kg_enrichment.normalize_dictionary --input "%RUNTIME_ENRICHED%" --output "%RUNTIME_NORMALIZED%"
python -m kg_enrichment.normalize_dictionary --input "%RUNTIME_ENRICHED%" --output "%RUNTIME_NORMALIZED%"
if errorlevel 1 (
    echo [ERROR] Step 3 failed: normalization command returned non-zero.
    exit /b 1
)
if not exist "%RUNTIME_NORMALIZED%" (
    echo [ERROR] Step 3 failed: normalized dictionary missing: %RUNTIME_NORMALIZED%
    exit /b 1
)

echo [STEP 4/4] Publishing normalized dictionary to schema_retrieval runtime path...
if not exist "schema_retrieval/kg_enrichment" (
    mkdir "schema_retrieval/kg_enrichment"
    if errorlevel 1 (
        echo [ERROR] Step 4 failed: could not create schema runtime directory.
        exit /b 1
    )
)
copy /Y "%RUNTIME_NORMALIZED%" "%RUNTIME_SCHEMA_NORMALIZED%" >nul
if errorlevel 1 (
    echo [ERROR] Step 4 failed: could not publish schema runtime normalized dictionary.
    exit /b 1
)
if not exist "%RUNTIME_SCHEMA_NORMALIZED%" (
    echo [ERROR] Step 4 failed: schema runtime normalized dictionary missing: %RUNTIME_SCHEMA_NORMALIZED%
    exit /b 1
)

echo [SUCCESS] Dictionary update completed with existing intelligent logic.
echo [OUTPUT] %PREV_BASE%
echo [OUTPUT] %PREV_LLM%
echo [OUTPUT] %MERGED_OUT%
echo [OUTPUT] %SYNC_REPORT%
echo [OUTPUT] %RUNTIME_ENRICHED%
echo [OUTPUT] %RUNTIME_NORMALIZED%
echo [OUTPUT] %RUNTIME_SCHEMA_NORMALIZED%

exit /b 0
