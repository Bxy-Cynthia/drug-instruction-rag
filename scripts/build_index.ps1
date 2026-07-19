$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$Python = "python"
if (Test-Path ".\.venv\Scripts\python.exe") {
  $Python = ".\.venv\Scripts\python.exe"
}

& $Python -m drug_rag.cli batch-build `
  --input-dir data/raw `
  --jsonl data/processed/all_drug_chunks.jsonl `
  --catalog-out data/processed/drug_catalog.json `
  --report-out data/processed/batch_report.json
