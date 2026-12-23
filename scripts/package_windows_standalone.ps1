param(
    [string]$OutDir = "dist\AquaSonic-Windows-Standalone",
    [string]$ModelsDir = "",
    [string]$FfmpegExe = ""
)

$ErrorActionPreference = "Stop"
Write-Host "=== Building AquaSonic Release Binaries (GUI + CLI) ===" -ForegroundColor Cyan
cargo build --release -p aquasonic-app -p aquasonic-cli

if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path "$OutDir\docs", "$OutDir\models", "$OutDir\bin" | Out-Null

Copy-Item "target\release\aquasonic-gui.exe" "$OutDir\"
Copy-Item "target\release\aquasonic.exe" "$OutDir\"
Copy-Item "docs\ARCHITECTURE_AND_DECISIONS.md" "$OutDir\docs\"
Copy-Item "docs\COLLEAGUE_QUICK_START.md" "$OutDir\docs\"
Copy-Item "README.md" "$OutDir\"

if ($ModelsDir -ne "" -and (Test-Path $ModelsDir)) {
    Write-Host "Bundling offline ONNX models from $ModelsDir..." -ForegroundColor Green
    Copy-Item -Recurse "$ModelsDir\*" "$OutDir\models\"
}
if ($FfmpegExe -ne "" -and (Test-Path $FfmpegExe)) {
    Write-Host "Bundling optional FFmpeg fallback from $FfmpegExe..." -ForegroundColor Green
    Copy-Item $FfmpegExe "$OutDir\bin\"
}

$zipPath = "$OutDir.zip"
if (Test-Path $zipPath) { Remove-Item -Force $zipPath }
Compress-Archive -Path "$OutDir\*" -DestinationPath $zipPath -Force
$sizeMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
Write-Host "=== Done! Created standalone package: $zipPath ($sizeMb MB) ===" -ForegroundColor Green