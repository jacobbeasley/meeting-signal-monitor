# Build lean Windows standalone portable ZIP + Inno Setup .exe installer
# Usage: .\packaging\build_installer.ps1
$ErrorActionPreference = "Stop"

$Root = Split-Path -Parent $PSScriptRoot
Push-Location $Root
try {
    Write-Host "1/4 Running PyInstaller (lean desktop bundle)..." -ForegroundColor Cyan
    uv run pyinstaller --noconfirm --clean packaging/msm_desktop.spec
    if ($LASTEXITCODE -ne 0) { throw "PyInstaller build failed." }

    Write-Host "2/4 Smoke-testing frozen MeetingSignalMonitor.exe..." -ForegroundColor Cyan
    $ExePath = Join-Path $Root "dist\MeetingSignalMonitor\MeetingSignalMonitor.exe"
    $env:QT_QPA_PLATFORM = "offscreen"
    $proc = Start-Process -FilePath $ExePath -ArgumentList "--smoke-test" -PassThru
    if (-not $proc.WaitForExit(45000)) {
        Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
        throw "Frozen executable smoke test timed out after 45s."
    }
    if ($proc.ExitCode -ne 0) { throw "Frozen executable smoke test failed (exit code $($proc.ExitCode))." }
    Write-Host "Frozen executable smoke test passed (exit code 0)!" -ForegroundColor Green

    $OutDir = Join-Path $Root "dist\installers"
    New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

    Write-Host "3/4 Creating portable ZIP archive..." -ForegroundColor Cyan
    $ZipPath = Join-Path $OutDir "MeetingSignalMonitor-3.0.0-win64-portable.zip"
    if (Test-Path $ZipPath) { Remove-Item $ZipPath -Force }
    Compress-Archive -Path (Join-Path $Root "dist\MeetingSignalMonitor\*") -DestinationPath $ZipPath

    Write-Host "4/4 Checking for Inno Setup (iscc)..." -ForegroundColor Cyan
    $IsccCmd = Get-Command "iscc" -ErrorAction SilentlyContinue
    $DefaultIscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    $IsccPath = if ($IsccCmd) { $IsccCmd.Source } elseif (Test-Path $DefaultIscc) { $DefaultIscc } else { $null }
    if ($IsccPath) {
        & $IsccPath (Join-Path $Root "packaging\windows_installer.iss")
        if ($LASTEXITCODE -ne 0) { throw "Inno Setup compilation failed." }
        Write-Host "Built Windows installer + portable ZIP in dist\installers\" -ForegroundColor Green
    } else {
        Write-Host "Inno Setup (iscc) not installed — created portable ZIP at $ZipPath" -ForegroundColor Yellow
    }
} finally {
    Pop-Location
}
