$ErrorActionPreference = "Stop"
$env:PYTHONIOENCODING="utf-8"

Write-Host "========================================="
Write-Host "DEEP LEARNING PIPELINE STARTING"
Write-Host "========================================="

Write-Host "`n[1/6] Running Data Cleaning Pipeline..."
.\venv\Scripts\python.exe -m src.data_cleaning

Write-Host "`n[2/6] Training Hierarchical Models (15 Epochs)..."
.\venv\Scripts\python.exe -m src.train hierarchical

Write-Host "`n[3/6] Evaluating Crop Classifier..."
.\venv\Scripts\python.exe -m src.evaluate crop

Write-Host "`n[4/6] Evaluating Cotton Pest Classifier..."
.\venv\Scripts\python.exe -m src.evaluate pest_cotton

Write-Host "`n[5/6] Evaluating Tomato Pest Classifier..."
.\venv\Scripts\python.exe -m src.evaluate pest_tomato

Write-Host "`n[6/6] Evaluating Rice Pest Classifier..."
.\venv\Scripts\python.exe -m src.evaluate pest_rice

Write-Host "`n========================================="
Write-Host "PIPELINE COMPLETED SUCCESSFULLY!"
Write-Host "Check the 'results/' and 'models/' directories for outputs."
Write-Host "========================================="
