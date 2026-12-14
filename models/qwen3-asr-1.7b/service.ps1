param([ValidateSet('start','stop','status')] [string]$Action = 'start')
$ErrorActionPreference = 'Stop'
$data = (Resolve-Path "$PSScriptRoot\..\..\..\Qwen3-ASR-1.7B").Path
$server = Join-Path $PSScriptRoot 'server.py'
$listener = Get-NetTCPConnection -LocalPort 18081 -State Listen -ErrorAction SilentlyContinue
if ($listener) {
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener.OwningProcess)"
    if (!$owner.CommandLine.Contains($server)) { throw 'Port 18081 belongs to another process' }
    if ($Action -eq 'stop') { Stop-Process -Id $owner.ProcessId; return }
} elseif ($Action -eq 'start') {
    $env:PYTHONUTF8 = '1'
    $process = Start-Process "$data\runtime\Scripts\python.exe" -ArgumentList "`"$server`"" -WorkingDirectory $data -WindowStyle Hidden -RedirectStandardError "$data\asr-stderr.log" -RedirectStandardOutput "$data\asr-stdout.log" -PassThru
    for ($i=0; $i -lt 90; $i++) {
        Start-Sleep -Seconds 1
        if ($process.HasExited) { Get-Content "$data\asr-stderr.log" -Tail 15; throw 'ASR startup failed' }
        if (Get-NetTCPConnection -LocalPort 18081 -State Listen -ErrorAction SilentlyContinue) { break }
    }
} else { Write-Output 'Stopped'; return }
Invoke-RestMethod 'http://127.0.0.1:18081/health'
