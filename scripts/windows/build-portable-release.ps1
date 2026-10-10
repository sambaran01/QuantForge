[CmdletBinding()]
param(
    [string]$CMakeExecutable = '',
    [switch]$AllowDirtySource
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$releaseDirectory = Join-Path $repositoryRoot 'releases\windows-x64'
$releaseParent = Split-Path -Parent $releaseDirectory
$buildTimestampUtc = [DateTime]::UtcNow

if (-not [Environment]::Is64BitOperatingSystem -or $env:PROCESSOR_ARCHITECTURE -ne 'AMD64') {
    throw 'The portable release builder supports Windows x64 only.'
}

$gitStatus = @(& git -C $repositoryRoot status --porcelain --untracked-files=all)
if ($LASTEXITCODE -ne 0) { throw 'Could not read Git status for release provenance.' }
if ($gitStatus.Count -gt 0 -and -not $AllowDirtySource) {
    throw 'Release build requires a clean source tree. Commit intended source changes first, or pass -AllowDirtySource for a non-release verification build.'
}

$cargoCommand = Get-Command cargo.exe -ErrorAction SilentlyContinue
$cargo = if ($cargoCommand) { $cargoCommand.Source } else { Join-Path $env:USERPROFILE '.cargo\bin\cargo.exe' }
if (-not (Test-Path -LiteralPath $cargo -PathType Leaf)) { throw 'Rust MSVC cargo.exe was not found on PATH or in the current user Cargo installation.' }
$cargoBin = Split-Path -Parent $cargo
$env:PATH = "$cargoBin;$env:PATH"

if (-not $CMakeExecutable) {
    $cmakeCommand = Get-Command cmake.exe -ErrorAction SilentlyContinue
    if ($cmakeCommand) {
        $CMakeExecutable = $cmakeCommand.Source
    }
    else {
        $knownCMake = Join-Path $env:TEMP 'QuantForge-CMake-4.4.4-portable\extracted\PFiles64\CMake\bin\cmake.exe'
        if (Test-Path -LiteralPath $knownCMake -PathType Leaf) { $CMakeExecutable = $knownCMake }
    }
}
if (-not (Test-Path -LiteralPath $CMakeExecutable -PathType Leaf)) {
    throw 'CMake was not found. Put the supported CMake executable on PATH or pass -CMakeExecutable.'
}
$CMakeExecutable = (Resolve-Path -LiteralPath $CMakeExecutable).Path
$cmakeDirectory = Split-Path -Parent $CMakeExecutable
$ctest = Join-Path $cmakeDirectory 'ctest.exe'
if (-not (Test-Path -LiteralPath $ctest -PathType Leaf)) { throw "CTest is missing next to CMake: $ctest" }

$npm = Get-Command npm.cmd -ErrorAction SilentlyContinue
if (-not $npm) { throw 'npm.cmd was not found. Node.js is a build prerequisite only.' }
$python = Get-Command python.exe -ErrorAction SilentlyContinue
if (-not $python) { throw 'Python 3.12 x64 is required to build the bundled quantization worker.' }

function Invoke-Checked([string]$Executable, [string[]]$Arguments, [string]$Description) {
    Write-Output "> $Description"
    & $Executable @Arguments
    if ($LASTEXITCODE -ne 0) { throw "$Description failed with exit code $LASTEXITCODE" }
}

function Get-Sha256Hex([string]$Path) {
    $stream = [IO.File]::OpenRead($Path)
    $sha256 = [Security.Cryptography.SHA256]::Create()
    try {
        return [BitConverter]::ToString($sha256.ComputeHash($stream)).Replace('-', '').ToLowerInvariant()
    }
    finally {
        $sha256.Dispose()
        $stream.Dispose()
    }
}

function Assert-ManagedRelease([string]$Path) {
    $manifestPath = Join-Path $Path 'manifest.json'
    if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) {
        throw "Existing release has no manifest and will not be replaced: $Path"
    }
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    if ($manifest.schema_version -ne 1 -or $manifest.product.name -ne 'QuantForge' -or -not $manifest.files) {
        throw "Existing release manifest is not a recognized QuantForge package: $Path"
    }

    $expected = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($entry in $manifest.files) {
        $relative = [string]$entry.path
        if ([IO.Path]::IsPathRooted($relative) -or $relative.Split('/') -contains '..') {
            throw "Existing manifest contains an unsafe path: $relative"
        }
        $fullPath = [IO.Path]::GetFullPath((Join-Path $Path $relative.Replace('/', '\')))
        $prefix = [IO.Path]::GetFullPath($Path).TrimEnd('\') + '\'
        if (-not $fullPath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            throw "Existing manifest path escapes the release directory: $relative"
        }
        $null = $expected.Add($relative.Replace('/', '\'))
        if (-not (Test-Path -LiteralPath $fullPath -PathType Leaf)) {
            throw "Existing release file is missing; preserving directory: $relative"
        }
        $file = Get-Item -LiteralPath $fullPath
        if ($file.Length -ne [long]$entry.bytes -or (Get-Sha256Hex $fullPath) -ne [string]$entry.sha256) {
            throw "Existing release file was modified; preserving directory: $relative"
        }
    }
    $expectedDirectories = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach ($relative in $expected) {
        $parent = Split-Path -Parent $relative
        while ($parent) {
            $null = $expectedDirectories.Add($parent)
            $parent = Split-Path -Parent $parent
        }
    }
    $actual = @(Get-ChildItem -LiteralPath $Path -File -Recurse | Where-Object { $_.Name -ne 'manifest.json' } |
        ForEach-Object { $_.FullName.Substring(([IO.Path]::GetFullPath($Path).TrimEnd('\') + '\').Length) })
    if ($actual.Count -ne $expected.Count -or @($actual | Where-Object { -not $expected.Contains($_) }).Count -gt 0) {
        throw "Existing release contains user or untracked files; preserving directory: $Path"
    }
    $actualDirectories = @(Get-ChildItem -LiteralPath $Path -Directory -Recurse | ForEach-Object {
        $_.FullName.Substring(([IO.Path]::GetFullPath($Path).TrimEnd('\') + '\').Length)
    })
    if (@($actualDirectories | Where-Object { -not $expectedDirectories.Contains($_) }).Count -gt 0) {
        throw "Existing release contains user or untracked directories; preserving directory: $Path"
    }

    $running = @(Get-Process -Name QuantForge -ErrorAction SilentlyContinue)
    foreach ($process in $running) {
        if (-not $process.Path -or $process.Path.Equals((Join-Path $Path 'QuantForge.exe'), [StringComparison]::OrdinalIgnoreCase)) {
            throw "QuantForge may be running from the release directory (PID $($process.Id)); close it before rebuilding."
        }
    }
}

function Set-ReleaseVerification([string]$Path) {
    $manifestPath = Join-Path $Path 'manifest.json'
    $manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
    $manifest.verification.packaged_startup = 'passed'
    $manifest.verification.vite_port_unbound = 'passed'
    $manifest.verification | Add-Member -NotePropertyName verified_utc -NotePropertyValue ([DateTime]::UtcNow.ToString('o')) -Force
    $json = ConvertTo-Json -InputObject $manifest -Depth 12
    [IO.File]::WriteAllText($manifestPath, $json + [Environment]::NewLine, [Text.UTF8Encoding]::new($false))
}

$stagingDirectory = Join-Path $releaseParent ('.windows-x64-staging-' + [Guid]::NewGuid().ToString('N'))
$backupDirectory = Join-Path $repositoryRoot ('build\windows-x64-backup-' + [Guid]::NewGuid().ToString('N'))
$promoted = $false
$powershellPath = (Get-Process -Id $PID).Path

try {
    $null = New-Item -ItemType Directory -Path $releaseParent -Force

    if (Test-Path -LiteralPath $releaseDirectory) {
        Assert-ManagedRelease $releaseDirectory
    }

    # These are trusted, repository-local build scripts. Scope the policy
    # exception to each child process; never change the user's persistent
    # PowerShell execution policy.
    $scriptPolicy = @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File')
    Invoke-Checked $powershellPath @($scriptPolicy + (Join-Path $repositoryRoot 'scripts\Provision-WindowsNative.ps1')) 'Provision and verify pinned native dependencies'

    $nativeBuildDirectory = Join-Path $repositoryRoot 'build\native\benchmark-worker'
    Invoke-Checked $CMakeExecutable @('-S', (Join-Path $repositoryRoot 'native\benchmark-worker'), '-B', $nativeBuildDirectory, '-G', 'Visual Studio 17 2022', '-A', 'x64') 'Configure native ONNX Runtime worker'
    Invoke-Checked $CMakeExecutable @('--build', $nativeBuildDirectory, '--config', 'Release') 'Build native ONNX Runtime worker'
    Invoke-Checked $ctest @('--test-dir', $nativeBuildDirectory, '-C', 'Release', '--output-on-failure') 'Run native CTest suite'

    Invoke-Checked $cargo @('build', '--manifest-path', (Join-Path $repositoryRoot 'Cargo.toml'), '--package', 'quantforge-cli', '--release', '--locked', '--offline') 'Build release CLI'
    Invoke-Checked $powershellPath @($scriptPolicy + (Join-Path $repositoryRoot 'workers\quantization\build_worker.ps1')) 'Build and smoke-test packaged quantization worker'

    Push-Location (Join-Path $repositoryRoot 'apps\desktop')
    try {
        Invoke-Checked $npm.Source @('run', 'tauri', '--', 'build', '--no-bundle') 'Build production Tauri app and bundled React frontend'
    }
    finally {
        Pop-Location
    }

    $desktopExecutable = Join-Path $repositoryRoot 'apps\desktop\src-tauri\target\release\QuantForge.exe'
    $cliExecutable = Join-Path $repositoryRoot 'target\release\quantforge.exe'
    Invoke-Checked $powershellPath @(
        $scriptPolicy + (Join-Path $repositoryRoot 'scripts\windows\package-portable.ps1'),
        '-DesktopExecutable', $desktopExecutable,
        '-OutputDirectory', $stagingDirectory,
        '-CliExecutable', $cliExecutable,
        '-BuildTimestampUtc', $buildTimestampUtc.ToString('o')
    ) 'Stage and hash complete portable bundle'

    if (Test-Path -LiteralPath $releaseDirectory) {
        Move-Item -LiteralPath $releaseDirectory -Destination $backupDirectory
    }
    Move-Item -LiteralPath $stagingDirectory -Destination $releaseDirectory
    $promoted = $true

    Invoke-Checked $powershellPath @(
        $scriptPolicy + (Join-Path $repositoryRoot 'scripts\windows\verify-portable-startup.ps1'),
        '-BundleDirectory', $releaseDirectory,
        '-StartupSeconds', '6',
        '-AllowRepositoryRelease'
    ) 'Verify repository-local release starts without Vite'
    Set-ReleaseVerification $releaseDirectory

    if (Test-Path -LiteralPath $backupDirectory) {
        Remove-Item -LiteralPath $backupDirectory -Recurse -Force
    }
    Write-Output "Repository-local portable release ready: $releaseDirectory\QuantForge.exe"
}
catch {
    if ($promoted -and (Test-Path -LiteralPath $releaseDirectory)) {
        try {
            Assert-ManagedRelease $releaseDirectory
            Remove-Item -LiteralPath $releaseDirectory -Recurse -Force
        }
        catch {
            throw "Release validation failed and the generated output was modified; preserving it at $releaseDirectory. Original error: $($_.Exception.Message)"
        }
    }
    if (Test-Path -LiteralPath $backupDirectory) {
        Move-Item -LiteralPath $backupDirectory -Destination $releaseDirectory
    }
    throw
}
finally {
    if (Test-Path -LiteralPath $stagingDirectory) {
        Remove-Item -LiteralPath $stagingDirectory -Recurse -Force
    }
}
