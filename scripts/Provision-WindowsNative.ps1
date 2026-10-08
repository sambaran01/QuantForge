[CmdletBinding()]
param(
    [string]$DependencyRoot = (Join-Path $PSScriptRoot '..\build\deps')
)

$ErrorActionPreference = 'Stop'
$dependencyRoot = [System.IO.Path]::GetFullPath($DependencyRoot)
$null = New-Item -ItemType Directory -Path $dependencyRoot -Force

$ortVersion = '1.30.0'
$ortPackageName = "microsoft.ml.onnxruntime.$ortVersion.nupkg"
$ortPackagePath = Join-Path $dependencyRoot $ortPackageName
$ortPackageUrl = "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/$ortVersion/$ortPackageName"
$ortSha512Base64 = 'xTgo+P2WWI1BrKQb91+G8YR1s/SFH07xZuc42kdgS2I6GLGOAKnMVhFqCk7nmce6L6ajho8wAcqixYAiwfE79g=='
$ortDestination = Join-Path $dependencyRoot "onnxruntime-$ortVersion"

if (-not (Test-Path -LiteralPath $ortPackagePath -PathType Leaf)) {
    & curl.exe --fail --location --retry 3 --max-time 300 --output $ortPackagePath $ortPackageUrl
    if ($LASTEXITCODE -ne 0) {
        throw "ONNX Runtime package download failed with curl exit code $LASTEXITCODE"
    }
}

$actualSha512 = (Get-FileHash -LiteralPath $ortPackagePath -Algorithm SHA512).Hash
$expectedSha512 = [Convert]::ToHexString([Convert]::FromBase64String($ortSha512Base64))
if ($actualSha512 -ne $expectedSha512) {
    throw "ONNX Runtime $ortVersion package SHA-512 mismatch"
}

$runtimeDll = Join-Path $ortDestination 'runtimes\win-x64\native\onnxruntime.dll'
if (-not (Test-Path -LiteralPath $runtimeDll -PathType Leaf)) {
    $null = New-Item -ItemType Directory -Path $ortDestination -Force
    Expand-Archive -LiteralPath $ortPackagePath -DestinationPath $ortDestination -Force
}

$jsonHeader = Join-Path $PSScriptRoot '..\native\third_party\nlohmann\json.hpp'
$expectedJsonHash = 'AAF127C04CB31C406E5B04A63F1AE89369FCCDE6D8FA7CDDA1ED4F32DFC5DE63'
if ((Get-FileHash -LiteralPath $jsonHeader -Algorithm SHA256).Hash -ne $expectedJsonHash) {
    throw 'Vendored nlohmann/json v3.12.0 header SHA-256 mismatch'
}

Write-Output "ONNX Runtime CPU SDK $ortVersion is ready at $ortDestination"
Write-Output 'nlohmann/json v3.12.0 header integrity verified'
