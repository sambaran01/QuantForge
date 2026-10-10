param(
    [Parameter(Mandatory = $true)]
    [string]$BundleDirectory,
    [ValidateRange(3, 60)]
    [int]$StartupSeconds = 6,
    [switch]$AllowRepositoryRelease
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path.TrimEnd('\') + '\'
$bundle = (Resolve-Path -LiteralPath $BundleDirectory).Path.TrimEnd('\') + '\'
if ($bundle.StartsWith($repoRoot, [StringComparison]::OrdinalIgnoreCase)) {
    $expectedRelease = [IO.Path]::GetFullPath((Join-Path $repoRoot 'releases\windows-x64')).TrimEnd('\') + '\'
    if (-not $AllowRepositoryRelease -or -not $bundle.Equals($expectedRelease, [StringComparison]::OrdinalIgnoreCase)) {
        throw "Portable startup verification must run outside the source repository, or use -AllowRepositoryRelease for exactly $expectedRelease."
    }
}

$configPath = Join-Path $repoRoot 'apps\desktop\src-tauri\tauri.conf.json'
$config = Get-Content -LiteralPath $configPath -Raw | ConvertFrom-Json
$frontend = [IO.Path]::GetFullPath((Join-Path (Split-Path -Parent $configPath) $config.build.frontendDist))
if (-not (Test-Path -LiteralPath (Join-Path $frontend 'index.html') -PathType Leaf)) {
    throw "Production frontend assets are missing from Tauri frontendDist: $frontend"
}
if ([string]::IsNullOrWhiteSpace($config.build.frontendDist)) {
    throw 'Tauri production frontendDist must be configured; a devUrl alone is not a distributable frontend.'
}

$requiredFiles = @(
    'QuantForge.exe',
    'resources\quantforge-cli.exe',
    'resources\quantforge-benchmark-worker.exe',
    'resources\onnxruntime.dll',
    'resources\onnxruntime_providers_shared.dll',
    'resources\quantization-worker\quantforge-quantization-worker.exe'
)
foreach ($relativePath in $requiredFiles) {
    $path = Join-Path $bundle $relativePath
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) {
        throw "Portable runtime dependency is missing: $relativePath"
    }
}

$listeners = @(Get-NetTCPConnection -State Listen -LocalPort 1420 -ErrorAction SilentlyContinue)
if ($listeners.Count -gt 0) {
    throw 'Port 1420 already has a listener; stop the development server before standalone verification.'
}

$executable = Join-Path $bundle 'QuantForge.exe'
$process = Start-Process -FilePath $executable -WorkingDirectory $bundle -PassThru
try {
    Start-Sleep -Seconds $StartupSeconds
    $process.Refresh()
    if ($process.HasExited) {
        throw "QuantForge.exe exited during standalone startup (exit code $($process.ExitCode))."
    }
    $listeners = @(Get-NetTCPConnection -State Listen -LocalPort 1420 -ErrorAction SilentlyContinue)
    if ($listeners.Count -gt 0) {
        throw 'QuantForge.exe startup depended on or launched a Vite development server on port 1420.'
    }
    Write-Output "PASS: $executable remained running for $StartupSeconds seconds from the portable directory with no port 1420 listener."
    Write-Output "Production frontendDist: $frontend"
    Write-Output "Process ID: $($process.Id)"
}
finally {
    if (-not $process.HasExited) {
        if (-not $process.CloseMainWindow()) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
        if (-not $process.WaitForExit(3000)) {
            Stop-Process -Id $process.Id -Force -ErrorAction SilentlyContinue
        }
    }
}
