param(
    [string]$OutDir = "dist\AquaSonic-v1.0.0-windows-x86_64",
    [string]$ModelsDir = "",
    [string]$FfmpegExe = ""
)

$ErrorActionPreference = "Stop"
Write-Host "=== Building AquaSonic v1.0.0 Release Binaries (GUI + CLI) ===" -ForegroundColor Cyan
cargo build --release -p aquasonic-app -p aquasonic-cli

if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path "$OutDir\docs", "$OutDir\assets\demo", "$OutDir\models", "$OutDir\bin" | Out-Null

# Core native executables
Copy-Item "target\release\aquasonic-gui.exe" "$OutDir\"
Copy-Item "target\release\aquasonic.exe" "$OutDir\"

# Complete documentation + Illustrated Colleague Tutorial + Verification Dossier + Engineering Chronicle + Bibliography + Citation metadata
Copy-Item "README.md", "LICENSE", "CITATION.cff" "$OutDir\"
Copy-Item "docs\*.md" "$OutDir\docs\" -ErrorAction SilentlyContinue
Copy-Item "docs\*.pdf" "$OutDir\docs\" -ErrorAction SilentlyContinue
Copy-Item "docs\*.docx" "$OutDir\docs\" -ErrorAction SilentlyContinue
Copy-Item "docs\*.bib" "$OutDir\docs\" -ErrorAction SilentlyContinue

# Verify core publication PDFs are present when built
foreach ($pdf in @(
    "AquaSonic_v1.0.0_Complete_Tutorial.pdf",
    "AquaSonic_v1.0.0_Verification_Dossier.pdf",
    "AquaSonic_v1.0.0_Engineering_Chronicle.pdf"
)) {
    if (Test-Path "docs\$pdf") {
        Copy-Item "docs\$pdf" "$OutDir\docs\" -Force
    }
}

# Native icons (ICO, PNG, SVG) & lightweight real bioacoustic demo clips
if (Test-Path "assets\logo.ico") { Copy-Item "assets\logo.ico" "$OutDir\assets\" }
if (Test-Path "assets\logo.png") { Copy-Item "assets\logo.png" "$OutDir\assets\" }
if (Test-Path "assets\logo.svg") { Copy-Item "assets\logo.svg" "$OutDir\assets\" }
if (Test-Path "assets\demo") { Copy-Item "assets\demo\*" "$OutDir\assets\demo\" -ErrorAction SilentlyContinue }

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