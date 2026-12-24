param([string]$Version = "0.1.0")
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
Set-Location $root

cargo build --release

$name = "ImageEnhancer-v$Version-win64"
$dist = Join-Path $root "dist\$name"
if (Test-Path $dist) { Remove-Item $dist -Recurse -Force }
New-Item -ItemType Directory -Force $dist | Out-Null

Copy-Item target\release\ImageEnhancer.exe $dist
Copy-Item target\release\ImageEnhancerCLI.exe $dist
Copy-Item target\release\onnxruntime.dll $dist
Copy-Item target\release\onnxruntime_providers_shared.dll $dist
Copy-Item target\release\DirectML.dll $dist
Copy-Item README.md $dist
Copy-Item runtime\ONNXRUNTIME_LICENSE.txt $dist

$zip = Join-Path $root "dist\$name.zip"
if (Test-Path $zip) { Remove-Item $zip -Force }
Compress-Archive -Path "$dist\*" -DestinationPath $zip
Write-Host "OK: $zip ($([math]::Round((Get-Item $zip).Length/1MB,1)) MB)"
