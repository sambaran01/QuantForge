param(
    [Parameter(Mandatory = $true)]
    [string]$DesktopExecutable,
    [string]$OutputDirectory = '',
    [string]$CliExecutable = '',
    [string]$NativeWorkerDirectory = '',
    [string]$QuantizationWorkerDirectory = '',
    [datetime]$BuildTimestampUtc = [datetime]::UtcNow
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path

function Resolve-RequiredFile([string]$Path, [string]$Label) {
    $resolved = (Resolve-Path -LiteralPath $Path -ErrorAction Stop).Path
    if (-not (Test-Path -LiteralPath $resolved -PathType Leaf)) {
        throw "$Label is not a file: $resolved"
    }
    return $resolved
}

function Resolve-RequiredDirectory([string]$Path, [string]$Label) {
    $resolved = (Resolve-Path -LiteralPath $Path -ErrorAction Stop).Path
    if (-not (Test-Path -LiteralPath $resolved -PathType Container)) {
        throw "$Label is not a directory: $resolved"
    }
    return $resolved
}

function Get-PeMachine([string]$Path) {
    $stream = [System.IO.File]::OpenRead($Path)
    try {
        $reader = [System.IO.BinaryReader]::new($stream)
        if ($reader.ReadUInt16() -ne 0x5A4D) {
            throw "Not a PE file (missing MZ signature): $Path"
        }
        $stream.Position = 0x3C
        $peOffset = $reader.ReadInt32()
        if ($peOffset -lt 64 -or $peOffset -gt ($stream.Length - 6)) {
            throw "Invalid PE header offset: $Path"
        }
        $stream.Position = $peOffset
        if ($reader.ReadUInt32() -ne 0x00004550) {
            throw "Not a PE file (missing PE signature): $Path"
        }
        return $reader.ReadUInt16()
    }
    finally {
        $stream.Dispose()
    }
}

function Get-Sha256([string]$Path) {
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

if (-not $CliExecutable) {
    $CliExecutable = Join-Path $repoRoot 'target\release\quantforge.exe'
}
if (-not $NativeWorkerDirectory) {
    $NativeWorkerDirectory = Join-Path $repoRoot 'build\native\benchmark-worker\Release'
}
if (-not $QuantizationWorkerDirectory) {
    $QuantizationWorkerDirectory = Join-Path $repoRoot 'build\quantization-package\quantforge-quantization-worker'
}

$desktop = Resolve-RequiredFile $DesktopExecutable 'QuantForge desktop executable'
$cli = Resolve-RequiredFile $CliExecutable 'QuantForge CLI executable'
$nativeDirectory = Resolve-RequiredDirectory $NativeWorkerDirectory 'Native worker directory'
$quantizationDirectory = Resolve-RequiredDirectory $QuantizationWorkerDirectory 'Quantization worker directory'
$nativeWorker = Resolve-RequiredFile (Join-Path $nativeDirectory 'quantforge-benchmark-worker.exe') 'Native benchmark worker'
$ortDll = Resolve-RequiredFile (Join-Path $nativeDirectory 'onnxruntime.dll') 'Native ONNX Runtime DLL'
$ortProvidersDll = Resolve-RequiredFile (Join-Path $nativeDirectory 'onnxruntime_providers_shared.dll') 'ONNX Runtime provider DLL'
$quantizationWorker = Resolve-RequiredFile (Join-Path $quantizationDirectory 'quantforge-quantization-worker.exe') 'Quantization worker executable'
$ortSource = Join-Path $repoRoot 'build\deps\onnxruntime-1.30.0'
$ortLicense = Resolve-RequiredFile (Join-Path $ortSource 'LICENSE') 'ONNX Runtime license'
$ortNotices = Resolve-RequiredFile (Join-Path $ortSource 'ThirdPartyNotices.txt') 'ONNX Runtime third-party notices'
$nlohmannLicense = Resolve-RequiredFile (Join-Path $repoRoot 'native\third_party\nlohmann\LICENSE.MIT') 'nlohmann license'

$desktopVersion = (Get-Item -LiteralPath $desktop).VersionInfo.ProductVersion
if ([string]::IsNullOrWhiteSpace($desktopVersion)) {
    throw 'QuantForge desktop executable has no ProductVersion metadata'
}
if (-not $OutputDirectory) {
    $OutputDirectory = Join-Path $repoRoot 'releases\windows-x64'
}
$outputParent = Split-Path -Parent $OutputDirectory
if (-not $outputParent) {
    throw 'Output directory must have a parent directory'
}
New-Item -ItemType Directory -Force -Path $outputParent | Out-Null
$outputParent = (Resolve-Path -LiteralPath $outputParent).Path
$output = Join-Path $outputParent (Split-Path -Leaf $OutputDirectory)
if (Test-Path -LiteralPath $output) {
    throw "Output already exists; refusing to overwrite release files: $output"
}

$resources = Join-Path $output 'resources'
$licenses = Join-Path $resources 'licenses'
$quantizerDestination = Join-Path $resources 'quantization-worker'
New-Item -ItemType Directory -Force -Path $resources, (Join-Path $licenses 'onnxruntime'), (Join-Path $licenses 'nlohmann'), $quantizerDestination | Out-Null
Copy-Item -LiteralPath $desktop -Destination (Join-Path $output 'QuantForge.exe')
Copy-Item -LiteralPath $cli -Destination (Join-Path $resources 'quantforge-cli.exe')
Copy-Item -LiteralPath $nativeWorker -Destination (Join-Path $resources 'quantforge-benchmark-worker.exe')
Copy-Item -LiteralPath $ortDll -Destination (Join-Path $resources 'onnxruntime.dll')
Copy-Item -LiteralPath $ortProvidersDll -Destination (Join-Path $resources 'onnxruntime_providers_shared.dll')
Get-ChildItem -LiteralPath $quantizationDirectory -Force | Copy-Item -Destination $quantizerDestination -Recurse -Force
Copy-Item -LiteralPath $ortLicense -Destination (Join-Path $licenses 'onnxruntime\LICENSE')
Copy-Item -LiteralPath $ortNotices -Destination (Join-Path $licenses 'onnxruntime\ThirdPartyNotices.txt')
Copy-Item -LiteralPath $nlohmannLicense -Destination (Join-Path $licenses 'nlohmann\LICENSE.MIT')

@'
QuantForge Windows x64 portable release

Run QuantForge.exe from this directory. Runtime workers and ONNX Runtime files are under resources\.
Choose a writable experiment output directory when starting an optimization. Models and experiments
are stored where you select them; the installation directory is not used for mutable experiment data.

This package includes the ONNX Runtime and nlohmann licenses in resources\licenses\.
The application uses the Windows WebView2 Runtime for its desktop UI. This portable bundle does not
install WebView2. No model optimization workflow uses network services.

See manifest.json for build provenance and SHA-256 hashes of packaged files.
'@ | Set-Content -LiteralPath (Join-Path $output 'README.txt') -Encoding utf8

$peFiles = Get-ChildItem -LiteralPath $output -File -Recurse | Where-Object { $_.Extension -in @('.exe', '.dll', '.pyd') }
foreach ($file in $peFiles) {
    $machine = Get-PeMachine $file.FullName
    if ($machine -ne 0x8664) {
        throw ('Portable release contains a non-x64 PE file ({0:X4}): {1}' -f $machine, $file.FullName)
    }
}

$hashes = Get-ChildItem -LiteralPath $output -File -Recurse |
    Where-Object { $_.Name -ne 'manifest.json' } |
    Sort-Object { $_.FullName.Substring($output.Length + 1).ToLowerInvariant() } |
    ForEach-Object {
        [ordered]@{
            path = $_.FullName.Substring($output.Length + 1).Replace('\', '/')
            bytes = $_.Length
            sha256 = Get-Sha256 $_.FullName
        }
    }

$rustcPath = (Get-Command rustc.exe -ErrorAction SilentlyContinue).Source
if (-not $rustcPath) {
    $rustcPath = Join-Path $env:USERPROFILE '.cargo\bin\rustc.exe'
}
$rustcVersion = if (Test-Path -LiteralPath $rustcPath) { (& $rustcPath -V).Trim() } else { 'unavailable during packaging' }
$tauriCargo = Get-Content (Join-Path $repoRoot 'apps\desktop\src-tauri\Cargo.toml') -Raw
$tauriVersion = [regex]::Match($tauriCargo, 'tauri\s*=\s*\{\s*version\s*=\s*"=([^\"]+)"').Groups[1].Value
$ortVersion = [regex]::Match((Get-Content (Join-Path $repoRoot 'workers\quantization\requirements.txt') -Raw), '(?m)^onnxruntime==([^\s\\]+)').Groups[1].Value
$gitCommit = (& git -C $repoRoot rev-parse HEAD).Trim()

$manifest = [ordered]@{
    schema_version = 1
    product = [ordered]@{ name = 'QuantForge'; version = $desktopVersion }
    source = [ordered]@{
        git_commit = $gitCommit
        working_tree_dirty = (@(& git -C $repoRoot status --porcelain --untracked-files=all)).Count -gt 0
    }
    build_timestamp_utc = $BuildTimestampUtc.ToUniversalTime().ToString('o')
    target = 'x86_64-pc-windows-msvc'
    build_profile = 'release'
    toolchain = [ordered]@{ rustc = $rustcVersion; tauri = $tauriVersion }
    runtime = [ordered]@{ onnx_runtime = $ortVersion; execution_provider = 'CPUExecutionProvider' }
    workers = [ordered]@{ benchmark_protocol = 1; quantization_protocol = 1; quantization_worker = 'bundled PyInstaller executable' }
    binary_architecture = 'x64'
    verification = [ordered]@{
        file_hashes = 'passed'
        pe_architecture = 'passed'
        pe_files_checked = $peFiles.Count
        packaged_startup = 'not_run'
        vite_port_unbound = 'not_run'
    }
    files = @($hashes)
}
$manifestJson = ConvertTo-Json -InputObject $manifest -Depth 8
[System.IO.File]::WriteAllText((Join-Path $output 'manifest.json'), $manifestJson + [Environment]::NewLine, [System.Text.UTF8Encoding]::new($false))

"Portable package created: $output"
"Packaged PE files checked as x64: $($peFiles.Count)"
"Files hashed in manifest: $($hashes.Count)"
"Package bytes: $((Get-ChildItem -LiteralPath $output -File -Recurse | Measure-Object Length -Sum).Sum)"
