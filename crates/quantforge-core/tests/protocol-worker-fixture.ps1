$request = [Console]::In.ReadToEnd() | ConvertFrom-Json
$requestId = $request.request_id
if ($env:QUANTFORGE_WORKER_FIXTURE -eq 'protocol-mismatch') {
    $requestId = 'mismatched-request'
}
$response = @{
    protocol_version = 1
    request_id = $requestId
    status = 'ok'
    result = @{ fixture = $true }
} | ConvertTo-Json -Compress -Depth 10
[Console]::Out.WriteLine($response)
[Console]::Error.Write('protocol fixture diagnostic')
