# Start complete BookVerse stack locally (MongoDB + FastAPI + Vite React)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location $ProjectRoot

$MongodExe = "D:\BookVerseData\mongodb-bin\mongodb-win32-x86_64-windows-8.0.6\bin\mongod.exe"
$MongoData = "D:\BookVerseData\mongodb"
$MongoLog  = "D:\BookVerseData\logs\mongod.log"

if (-not (Get-Process mongod -ErrorAction SilentlyContinue)) {
  if (Test-Path $MongodExe) {
    Write-Host "[BookVerse] Starting portable MongoDB 8.0.6..." -ForegroundColor Cyan
    New-Item -ItemType Directory -Force -Path $MongoData | Out-Null
    New-Item -ItemType Directory -Force -Path (Split-Path $MongoLog) | Out-Null
    Start-Process -FilePath $MongodExe -ArgumentList "--dbpath `"$MongoData`" --bind_ip 127.0.0.1 --port 27017 --logpath `"$MongoLog`" --logappend" -WindowStyle Hidden
    Start-Sleep -Seconds 3
  } else {
    Write-Warning "Portable MongoDB not found at $MongodExe. Ensure MongoDB is listening on 127.0.0.1:27017."
  }
} else {
  Write-Host "[BookVerse] MongoDB already running." -ForegroundColor Green
}

Write-Host "[BookVerse] Starting FastAPI backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
Start-Process -FilePath "$ProjectRoot\.venv\Scripts\python.exe" -ArgumentList "-m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000" -WorkingDirectory $ProjectRoot

Start-Sleep -Seconds 2
Write-Host "[BookVerse] Starting React frontend on http://localhost:5173 ..." -ForegroundColor Cyan
Start-Process -FilePath "npm.cmd" -ArgumentList "run dev" -WorkingDirectory "$ProjectRoot\frontend"

Write-Host ""
Write-Host "BookVerse launched!" -ForegroundColor Green
Write-Host "  Frontend: http://localhost:5173"
Write-Host "  Backend:  http://127.0.0.1:8000/docs"
Write-Host "  Health:   http://127.0.0.1:8000/api/ready"
