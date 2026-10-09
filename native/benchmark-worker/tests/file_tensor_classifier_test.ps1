param(
    [Parameter(Mandatory = $true)][string]$Worker,
    [Parameter(Mandatory = $true)][string]$Model
)

$ErrorActionPreference = 'Stop'
$tensorPath = Join-Path $env:TEMP "quantforge-native-tensor-$PID.f32"
try {
    $values = [single[]]@(1.0, 2.0, 3.0)
    $bytes = [byte[]]::new($values.Length * 4)
    for ($index = 0; $index -lt $values.Length; $index++) {
        [BitConverter]::GetBytes($values[$index]).CopyTo($bytes, $index * 4)
    }
    [IO.File]::WriteAllBytes($tensorPath, $bytes)

    $inputs = @{ model_path = $Model; input_file_path = $tensorPath; input_name = 'input'; sample_count = 1; sample_shape = @(1, 3) }
    $evaluation = @{ protocol_version = 1; request_id = 'ctest-file-eval'; operation = 'evaluate_top1'; inputs = $inputs; settings = @{ graph_optimization_level = 'disable' }; limits = @{ timeout_seconds = 30 }; output_dir = 'runs/test' } |
        ConvertTo-Json -Compress -Depth 8 | & $Worker | ConvertFrom-Json
    if ($evaluation.status -ne 'ok' -or $evaluation.result.class_count -ne 2 -or $evaluation.result.predictions.Count -ne 1) {
        throw "File-backed evaluation failed: $($evaluation | ConvertTo-Json -Compress -Depth 8)"
    }

    $benchmarkSettings = @{ warmup_runs = 1; rounds = 2; runs_per_round = 2; intra_op_threads = 1; graph_optimization_level = 'disable' }
    $benchmark = @{ protocol_version = 1; request_id = 'ctest-file-benchmark'; operation = 'benchmark_file'; inputs = $inputs; settings = $benchmarkSettings; limits = @{ timeout_seconds = 30 }; output_dir = 'runs/test' } |
        ConvertTo-Json -Compress -Depth 8 | & $Worker | ConvertFrom-Json
    if ($benchmark.status -ne 'ok' -or $benchmark.result.sample_count -ne 4 -or $benchmark.result.workload_sample_count -ne 1) {
        throw "File-backed benchmark failed: $($benchmark | ConvertTo-Json -Compress -Depth 8)"
    }
    Write-Output 'Generic [1,3] classifier inference and serial benchmark passed.'
}
finally {
    Remove-Item -LiteralPath $tensorPath -Force -ErrorAction SilentlyContinue
}
