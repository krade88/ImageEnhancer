param([string]$Version)
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

cargo build --release --locked
if ($LASTEXITCODE -ne 0) { throw "Release build failed" }
$builtVersion = (& .\target\release\ImageEnhancerCLI.exe --version) -replace '^ImageEnhancerCLI ', ''
if ($LASTEXITCODE -ne 0 -or $builtVersion -notmatch '^\d+\.\d+\.\d+$') {
    throw "Cannot identify the built version"
}
if ($Version -and $Version -ne $builtVersion) { throw "Expected $Version, built $builtVersion" }
$Version = $builtVersion

$name = "ImageEnhancer-v$Version-win64"
$dist = Join-Path $root "dist\$name"
New-Item -ItemType Directory -Force $dist | Out-Null

$files = Copy-Item -PassThru -Destination $dist -LiteralPath @(
    'target\release\ImageEnhancer.exe',
    'target\release\ImageEnhancerCLI.exe',
    'runtime\onnxruntime.dll',
    'runtime\onnxruntime_providers_shared.dll',
    'runtime\DirectML.dll',
    'README.md',
    'runtime\ONNXRUNTIME_LICENSE.txt'
)

$zip = Join-Path $root "dist\$name.zip"
Compress-Archive -LiteralPath $files.FullName -DestinationPath $zip -Force
Write-Host "OK: $zip ($([math]::Round((Get-Item $zip).Length/1MB,1)) MB)"
