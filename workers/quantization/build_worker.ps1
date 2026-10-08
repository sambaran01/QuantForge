[CmdletBinding()]
param(
    [string]$OutputDirectory = "build/quantization-package"
)

$ErrorActionPreference = "Stop"
$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot "../..")).Path
$outputPath = Join-Path $repositoryRoot $OutputDirectory
$resolvedBuildRoot = [System.IO.Path]::GetFullPath((Join-Path $repositoryRoot "build"))
$resolvedOutputPath = [System.IO.Path]::GetFullPath($outputPath)
$relativeOutputPath = [System.IO.Path]::GetRelativePath($resolvedBuildRoot, $resolvedOutputPath)
if ([System.IO.Path]::IsPathRooted($relativeOutputPath) -or $relativeOutputPath -eq ".." -or $relativeOutputPath.StartsWith("..\", [System.StringComparison]::Ordinal)) {
    throw "Quantization worker output must stay under the repository build directory."
}

$hostPython = Get-Command python -ErrorAction Stop
$platform = & $hostPython.Source -c "import struct,sys; print('{}:{}.{}:{}'.format(sys.platform,sys.version_info.major,sys.version_info.minor,struct.calcsize('P')*8))"
if ($LASTEXITCODE -ne 0 -or $platform.Trim() -ne "win32:3.12:64") {
    throw "The Windows worker build currently requires 64-bit Windows Python 3.12 at build time."
}

$buildEnvironment = Join-Path $repositoryRoot "build/quantization-build-env"
if (-not (Test-Path (Join-Path $buildEnvironment "Scripts/python.exe"))) {
    & $hostPython.Source -m venv $buildEnvironment
    if ($LASTEXITCODE -ne 0) { throw "Could not create the isolated quantization build environment." }
}
$python = Join-Path $buildEnvironment "Scripts/python.exe"
& $python -m pip install --disable-pip-version-check --force-reinstall --no-deps --require-hashes -r (Join-Path $PSScriptRoot "requirements.txt") -r (Join-Path $PSScriptRoot "requirements-packaging.txt")
if ($LASTEXITCODE -ne 0) { throw "Could not install the pinned quantization build dependencies." }

$arguments = @(
    "-m", "PyInstaller", "--noconfirm", "--clean", "--onedir",
    "--name", "quantforge-quantization-worker",
    "--distpath", $resolvedOutputPath,
    "--workpath", (Join-Path $repositoryRoot "build/quantization-pyinstaller"),
    "--specpath", (Join-Path $repositoryRoot "build/quantization-pyinstaller"),
    "--collect-binaries", "onnx",
    "--collect-binaries", "onnxruntime",
    "--collect-data", "onnxruntime",
    "--collect-submodules", "onnxruntime.quantization",
    "--hidden-import", "onnx",
    "--hidden-import", "onnx.checker",
    "--hidden-import", "onnx.external_data_helper",
    "--hidden-import", "onnxruntime.transformers.fusion_utils",
    "--hidden-import", "onnxruntime.transformers.onnx_model",
    "--hidden-import", "onnxruntime.transformers.float16",
    (Join-Path $PSScriptRoot "worker.py")
)
& $python @arguments
if ($LASTEXITCODE -ne 0) { throw "PyInstaller failed to build the quantization worker." }

$worker = Join-Path $resolvedOutputPath "quantforge-quantization-worker/quantforge-quantization-worker.exe"
& $python (Join-Path $PSScriptRoot "package_smoke_test.py") $worker
if ($LASTEXITCODE -ne 0) { throw "Standalone quantization runtime smoke test failed." }
Write-Output "Built and offline-quantization-verified: $worker"
