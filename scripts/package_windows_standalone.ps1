param(
    [string]$OutDir = "dist\Soniclet-v1.0.0-windows-x86_64",
    [string]$ModelsDir = "",
    [string]$FfmpegExe = ""
)

$ErrorActionPreference = "Stop"

Write-Host "=== Step 1: Syncing Publication PDFs into ui/public/docs ===" -ForegroundColor Cyan
New-Item -ItemType Directory -Force -Path "ui\public\docs" | Out-Null
foreach ($pdf in @(
    "Tutorial.pdf",
    "Verification_Dossier.pdf",
    "Engineering_Chronicle.pdf"
)) {
    if (Test-Path "docs\$pdf") {
        Copy-Item "docs\$pdf" "ui\public\docs\$pdf" -Force
    }
}

Write-Host "=== Step 2: Building React + WebGL2 UI (ui/dist) BEFORE Tauri compile ===" -ForegroundColor Cyan
Push-Location "ui"
try {
    if (-not (Test-Path "node_modules")) {
        npm ci
        if ($LASTEXITCODE -ne 0) { throw "npm ci failed with exit code $LASTEXITCODE" }
    }
    npm run build
    if ($LASTEXITCODE -ne 0) { throw "npm run build failed with exit code $LASTEXITCODE" }
}
finally {
    Pop-Location
}

Write-Host "=== Step 3: Building Soniclet v1.0.0 Release Binaries (Desktop GUI + CLI) ===" -ForegroundColor Cyan
cargo build --release -p soniclet-desktop -p soniclet-cli
if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }

if (Test-Path $OutDir) { Remove-Item -Recurse -Force $OutDir }
New-Item -ItemType Directory -Force -Path "$OutDir\docs", "$OutDir\assets\demo", "$OutDir\models", "$OutDir\bin" | Out-Null

# Core native executables
Copy-Item "target\release\Soniclet.exe" "$OutDir\"
Copy-Item "target\release\soniclet-cli.exe" "$OutDir\"

# Complete documentation + Tutorial + Verification Dossier + Engineering Chronicle + Bibliography + Citation metadata
Copy-Item "README.md", "LICENSE", "CITATION.cff" "$OutDir\"
Copy-Item "docs\*.md" "$OutDir\docs\" -ErrorAction SilentlyContinue
Copy-Item "docs\*.pdf" "$OutDir\docs\" -ErrorAction SilentlyContinue
Copy-Item "docs\*.docx" "$OutDir\docs\" -ErrorAction SilentlyContinue
Copy-Item "docs\*.bib" "$OutDir\docs\" -ErrorAction SilentlyContinue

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
