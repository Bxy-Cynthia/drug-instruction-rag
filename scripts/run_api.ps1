$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

if (Test-Path ".\.venv\Scripts\python.exe") {
  .\.venv\Scripts\python.exe -m uvicorn drug_rag.api.main:app --host 127.0.0.1 --port 8000 --reload
} else {
  python -m uvicorn drug_rag.api.main:app --host 127.0.0.1 --port 8000 --reload
}
