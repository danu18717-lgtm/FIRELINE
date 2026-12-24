# Run the bundled production dashboard and API using installed Python dependencies.
$ErrorActionPreference = "Stop"
$env:OMP_NUM_THREADS = "1"
$project = $PSScriptRoot
if (-not (Test-Path -LiteralPath (Join-Path $project "frontend/dist/index.html"))) {
    throw "Missing dashboard. Run npm ci and npm run build from frontend."
}
Push-Location (Join-Path $project "backend")
try {
    Write-Host "FIRELINE dashboard and API at http://127.0.0.1:8000/  (Ctrl+C to stop)"
    $venv = Join-Path $project ".venv/Scripts/python.exe"
    if (Test-Path -LiteralPath $venv) {
        & $venv -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    } else {
        py -3.13 -m uvicorn app.main:app --host 127.0.0.1 --port 8000
    }
} finally {
    Pop-Location
}
