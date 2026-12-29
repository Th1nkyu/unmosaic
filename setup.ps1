$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$Engines = Join-Path $Root "engines"
$Bin = Join-Path $Root "bin"
$Venv = Join-Path $Root ".venv"

New-Item -ItemType Directory -Force -Path $Engines, $Bin | Out-Null

$Repos = @(
    @{ Name = "unpixel";       Url = "https://github.com/oioio-space/unpixel.git" },
    @{ Name = "mosaic-lens";   Url = "https://github.com/huhuowo/mosaic-lens.git" },
    @{ Name = "wechat-mosaic"; Url = "https://github.com/enoughnow/wechat-mosaic.git" }
)

foreach ($repo in $Repos) {
    $dest = Join-Path $Engines $repo.Name
    if (-not (Test-Path $dest)) {
        Write-Host "[clone] $($repo.Name)..."
        git clone --depth 1 $repo.Url $dest
    } else {
        Write-Host "[skip] $($repo.Name) already cloned."
    }
}

$UnpixelExe = Join-Path $Bin "unpixel.exe"
$UnpixelMcpExe = Join-Path $Bin "unpixel-mcp.exe"
Push-Location (Join-Path $Engines "unpixel")
try {
    $env:CGO_ENABLED = "0"
    if (-not (Test-Path $UnpixelExe)) {
        Write-Host "[build] unpixel.exe..."
        go build -o $UnpixelExe ./cmd/unpixel
    }
    if (-not (Test-Path $UnpixelMcpExe)) {
        Write-Host "[build] unpixel-mcp.exe..."
        go build -o $UnpixelMcpExe ./cmd/unpixel-mcp
    }
} finally {
    Pop-Location
}

if (-not (Test-Path (Join-Path $Venv "Scripts\python.exe"))) {
    Write-Host "[venv] Creating $Venv..."
    python -m venv $Venv
}

$Py = Join-Path $Venv "Scripts\python.exe"
$Pip = Join-Path $Venv "Scripts\pip.exe"
Write-Host "[pip] Installing dependencies..."
& $Pip install --upgrade "Pillow>=10.3" "numpy>=1.24" "freetype-py>=2.5" "fonttools>=4.40" "pytest>=8.0"
& $Pip install -e $Root --no-build-isolation --no-deps

Write-Host "[check] Running unmosaic check..."
& (Join-Path $Venv "Scripts\unmosaic.exe") check
