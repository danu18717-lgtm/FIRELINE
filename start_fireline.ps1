# FIRELINE Startup Script (Backend + Frontend)
$PythonExe = (Get-Command py -ErrorAction Stop).Source
if (-not $env:OMP_NUM_THREADS) { $env:OMP_NUM_THREADS = "1" }
$RootDir = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting FIRELINE Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -WindowStyle Hidden -FilePath $PythonExe -ArgumentList "-3.13 -m uvicorn app.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory (Join-Path $RootDir "backend")

Write-Host "Starting FIRELINE Frontend on http://127.0.0.1:5173 ..." -ForegroundColor Cyan
Start-Process -WindowStyle Hidden -FilePath "cmd.exe" -ArgumentList "/c npm run dev -- --host 127.0.0.1 --port 5173" -WorkingDirectory (Join-Path $RootDir "frontend")

Write-Host "FIRELINE is starting. Open http://127.0.0.1:5173/ in your browser." -ForegroundColor Green
