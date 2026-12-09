# Launch the dashboard (opens http://localhost:8501 in your browser).
#   powershell -ExecutionPolicy Bypass -File demo.ps1
Set-Location $PSScriptRoot
if (-not (Test-Path .\models\classifier_int8.tflite)) {
    Write-Host "No trained model found - running the pipeline first (about 2-3 minutes)..."
    & .\.venv\Scripts\python.exe scripts\run_pipeline.py --skip-tests
}
# server runs headless (no first-run prompt); open the browser a few seconds later
Start-Job { Start-Sleep 4; Start-Process "http://localhost:8501" } | Out-Null
& .\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
