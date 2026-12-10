# Skrypt uruchomienia workera w tle 24/7 (raporty 08:00/20:00 + alerty asynchroniczne)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "Uruchamianie workera 24/7 (Ctrl+C aby zatrzymac)..." -ForegroundColor Cyan
& ".\.venv\Scripts\python.exe" worker.py --daemon
