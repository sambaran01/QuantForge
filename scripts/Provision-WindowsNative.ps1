[CmdletBinding()]
param(
    [string]$DependencyRoot = ''
)

$ErrorActionPreference = 'Stop'
if ([string]::IsNullOrWhiteSpace($DependencyRoot)) {
    # Windows PowerShell 5.1 evaluates parameter defaults before initializing
    # $PSScriptRoot. Resolve this default in the script body instead.
    $DependencyRoot = Join-Path $PSScriptRoot '..\build\deps'
}
$dependencyRoot = [System.IO.Path]::GetFullPath($DependencyRoot)
$null = New-Item -ItemType Directory -Path $dependencyRoot -Force

function Get-HashHex([string]$Path, [string]$Algorithm) {
    $stream = [IO.File]::OpenRead($Path)
    $hasher = [Security.Cryptography.HashAlgorithm]::Create($Algorithm)
    if ($null -eq $hasher) { $stream.Dispose(); throw "Hash algorithm is unavailable: $Algorithm" }
    try {
        return [BitConverter]::ToString($hasher.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
    }
    finally {
        $hasher.Dispose()
        $stream.Dispose()
    }
}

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

$actualSha512 = Get-HashHex $ortPackagePath 'SHA512'
$expectedSha512 = [BitConverter]::ToString([Convert]::FromBase64String($ortSha512Base64)).Replace('-', '').ToLowerInvariant()
if ($actualSha512 -ne $expectedSha512) {
    throw "ONNX Runtime $ortVersion package SHA-512 mismatch"
}

$runtimeDll = Join-Path $ortDestination 'runtimes\win-x64\native\onnxruntime.dll'
if (-not (Test-Path -LiteralPath $runtimeDll -PathType Leaf)) {
    $null = New-Item -ItemType Directory -Path $ortDestination -Force
    # NuGet packages are ZIP archives, but Expand-Archive rejects the .nupkg
    # extension. ZipFile reads the verified package by content instead.
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($ortPackagePath, $ortDestination)
}

$jsonHeader = Join-Path $PSScriptRoot '..\native\third_party\nlohmann\json.hpp'
$expectedJsonHash = 'aaf127c04cb31c406e5b04a63f1ae89369fccde6d8fa7cdda1ed4f32dfc5de63'
$actualJsonHash = Get-HashHex $jsonHeader 'SHA256'
if ($actualJsonHash -ne $expectedJsonHash) {
    throw "Vendored nlohmann/json v3.12.0 header SHA-256 mismatch (expected $expectedJsonHash, got $actualJsonHash)"
}

Write-Output "ONNX Runtime CPU SDK $ortVersion is ready at $ortDestination"
Write-Output 'nlohmann/json v3.12.0 header integrity verified'
