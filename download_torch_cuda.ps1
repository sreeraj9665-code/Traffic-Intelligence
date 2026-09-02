Write-Host "=== TrafficVision AI - PyTorch CUDA Installer ===" -ForegroundColor Cyan
Write-Host "Downloading PyTorch 2.6.0 + CUDA 12.4 (~2.5 GB)" -ForegroundColor Yellow
Write-Host "This download supports resume if interrupted." -ForegroundColor Gray
Write-Host ""

$torch_url = "https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-cp310-cp310-win_amd64.whl"
$tv_url    = "https://download.pytorch.org/whl/cu124/torchvision-0.21.0%2Bcu124-cp310-cp310-win_amd64.whl"
$dest_dir  = "$PSScriptRoot"
$torch_whl = "$dest_dir\torch_cu124.whl"
$tv_whl    = "$dest_dir\torchvision_cu124.whl"

# Download torch
if (-not (Test-Path $torch_whl) -or (Get-Item $torch_whl).Length -lt 1000000) {
    Write-Host "Step 1/3: Downloading torch wheel..." -ForegroundColor Green
    Import-Module BitsTransfer
    Start-BitsTransfer -Source $torch_url -Destination $torch_whl -DisplayName "PyTorch 2.6.0+cu124" -Description "2.5 GB CUDA wheel"
    Write-Host "torch download complete." -ForegroundColor Green
} else {
    Write-Host "Step 1/3: torch wheel already downloaded, skipping." -ForegroundColor Green
}

# Download torchvision
if (-not (Test-Path $tv_whl) -or (Get-Item $tv_whl).Length -lt 100000) {
    Write-Host "Step 2/3: Downloading torchvision wheel..." -ForegroundColor Green
    Start-BitsTransfer -Source $tv_url -Destination $tv_whl -DisplayName "torchvision 0.21.0+cu124" -Description "CUDA wheel"
    Write-Host "torchvision download complete." -ForegroundColor Green
} else {
    Write-Host "Step 2/3: torchvision wheel already downloaded, skipping." -ForegroundColor Green
}

# Install both
Write-Host "Step 3/3: Installing wheels..." -ForegroundColor Green
pip install "$torch_whl" "$tv_whl" --force-reinstall --no-deps
pip install "$torch_whl" --force-reinstall

Write-Host ""
Write-Host "=== Verifying installation ===" -ForegroundColor Cyan
python -c "import torch; print('torch:', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A')"

Write-Host ""
Write-Host "Done! You can now launch TrafficVision AI with run_app.bat" -ForegroundColor Green
Write-Host "Press any key to exit..."
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")
