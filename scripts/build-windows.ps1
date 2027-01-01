# Builds the Windows Meeting Transcriber installers (MSI and NSIS).
#
# First builds the native STT worker (mt-stt-worker) and copies it to app\src-tauri\binaries as the
# Tauri sidecar mt-stt-worker-<triple>.exe; the sidecar is declared only for `cargo tauri build`.
#
# Output: target/release/bundle/msi/*.msi and target/release/bundle/nsis/*.exe
# Usage:  powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1

$ErrorActionPreference = 'Stop'

$repoRoot = Split-Path -Parent $PSScriptRoot
$tauriDir = Join-Path $repoRoot 'app\src-tauri'
$bundleDir = Join-Path $repoRoot 'target\release\bundle'
$sidecarName = 'mt-stt-worker'
$sidecarConfig = '{"bundle":{"externalBin":["binaries/mt-stt-worker"]}}'

function Require-Command([string]$name, [string]$hint) {
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) {
        throw "Falta '$name' en el PATH. $hint"
    }
}

Require-Command 'cargo' 'Instala Rust desde https://rustup.rs'
Require-Command 'rustc' 'Instala Rust desde https://rustup.rs'

$tauriOk = $false
try {
    $prevPref = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    & cargo tauri --version *> $null
    $tauriOk = ($LASTEXITCODE -eq 0)
} catch {
    $tauriOk = $false
} finally {
    $ErrorActionPreference = $prevPref
}
if (-not $tauriOk) {
    throw "Falta 'cargo tauri'. Instalalo con: cargo install tauri-cli --version '^2'"
}

$hostTriple = (& rustc -vV | Select-String '^host: ').ToString().Substring(6).Trim()
Write-Host "==> cargo build --release -p mt-stt --bin $sidecarName ($hostTriple)" -ForegroundColor Cyan
Push-Location $repoRoot
try {
    & cargo build --release -p mt-stt --bin $sidecarName
    if ($LASTEXITCODE -ne 0) {
        throw "cargo build de $sidecarName fallo con codigo $LASTEXITCODE"
    }
} finally {
    Pop-Location
}
$binariesDir = Join-Path $tauriDir 'binaries'
New-Item -ItemType Directory -Force -Path $binariesDir | Out-Null
Copy-Item -Force (Join-Path $repoRoot "target\release\$sidecarName.exe") (Join-Path $binariesDir "$sidecarName-$hostTriple.exe")

# The JSON goes through a file: PowerShell quoting of inline JSON differs between versions.
$sidecarConfigFile = Join-Path ([System.IO.Path]::GetTempPath()) 'meeting-transcriber-sidecar.json'
Set-Content -Path $sidecarConfigFile -Value $sidecarConfig -Encoding ascii

Write-Host '==> cargo tauri build --bundles msi,nsis' -ForegroundColor Cyan
Push-Location $tauriDir
try {
    & cargo tauri build --bundles msi,nsis --config $sidecarConfigFile
    if ($LASTEXITCODE -ne 0) {
        throw "cargo tauri build fallo con codigo $LASTEXITCODE"
    }
} finally {
    Pop-Location
}

Write-Host '==> Instaladores generados' -ForegroundColor Green
$installers = @()
$msiDir = Join-Path $bundleDir 'msi'
$nsisDir = Join-Path $bundleDir 'nsis'
if (Test-Path $msiDir) {
    $installers += Get-ChildItem -Path $msiDir -Filter '*.msi' -File
}
if (Test-Path $nsisDir) {
    $installers += Get-ChildItem -Path $nsisDir -Filter '*.exe' -File
}
if ($installers.Count -eq 0) {
    throw "No se encontro ningun instalador en $bundleDir"
}
$installers | ForEach-Object { Write-Host $_.FullName }
