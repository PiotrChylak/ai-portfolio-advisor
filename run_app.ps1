# Skrypt szybkiego uruchomienia aplikacji webowej (Dashboard Streamlit)
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location $ScriptDir

Write-Host "Uruchamianie Systemu Wieloagentowego AI (Streamlit Dashboard)..." -ForegroundColor Cyan
& ".\.venv\Scripts\streamlit.exe" run app.py
