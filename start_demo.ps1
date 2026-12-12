$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not (Test-Path -LiteralPath '.venv\Scripts\python.exe')) {
    py -3.12 -m venv .venv
    & '.\.venv\Scripts\python.exe' -m pip install -r requirements-runtime.txt
}
Write-Host 'Open http://127.0.0.1:8000 . Press Ctrl+C to stop.'
& '.\.venv\Scripts\python.exe' -m uvicorn creditlab.api:app --host 127.0.0.1 --port 8000
