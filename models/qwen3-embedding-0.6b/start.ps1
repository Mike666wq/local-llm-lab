param([ValidateSet('start','status','stop')][string]$Action = 'start')
$ErrorActionPreference = 'Stop'
$bindAddress = if ($env:EMBEDDING_BIND) { $env:EMBEDDING_BIND } else { '0.0.0.0' }
if ($bindAddress -notin @('127.0.0.1','0.0.0.0')) { throw 'Invalid EMBEDDING_BIND' }
$root = [IO.Path]::GetFullPath("$PSScriptRoot\..\..\..\Qwen3-Embedding-0.6B")
$exe = "$root\runtime\b13267\llama-server.exe"
$model = "$root\weights\Qwen3-Embedding-0.6B-Q8_0.gguf"
$listener = @(Get-NetTCPConnection -LocalPort 18082 -State Listen -ErrorAction SilentlyContinue)
if ($listener.Count) {
    if ($listener.Count -ne 1) { throw 'Multiple listeners on port 18082' }
    $owner = Get-CimInstance Win32_Process -Filter "ProcessId=$($listener[0].OwningProcess)"
    if ($owner.ExecutablePath -ne $exe -or !$owner.CommandLine.Contains($model)) { throw 'Another service owns 18082' }
    if ($Action -eq 'stop') { Stop-Process -Id $owner.ProcessId; return }
    if ($Action -eq 'status') { $listener | Select-Object LocalAddress,LocalPort,OwningProcess; return }
    throw 'Port 18082 is already in use. Existing server unchanged.'
}
if ($Action -ne 'start') { Write-Output 'Stopped'; return }
if (!(Test-Path $exe) -or !(Test-Path $model)) { throw 'Run install.ps1 first.' }
New-Item -ItemType Directory -Force -Path "$root\logs" | Out-Null
$log = "$root\logs\server-$PID"
$argsList = @('--host',$bindAddress,'--port','18082','-m',"`"$model`"",'-a','text-embedding-qwen3-embedding-0.6b','--embedding','--pooling','last','-ngl','0','-t','4','-tb','4','-np','1','-c','2048','-b','2048','-ub','2048')
$proc = Start-Process $exe -ArgumentList $argsList -WindowStyle Hidden -RedirectStandardOutput "$log.out.log" -RedirectStandardError "$log.err.log" -PassThru
for ($i = 0; $i -lt 60; $i++) {
    if ($proc.HasExited) { Get-Content "$log.err.log" -Tail 15; throw 'Server exited' }
    try { $health = Invoke-RestMethod 'http://127.0.0.1:18082/health' -TimeoutSec 2 } catch { $health = $null }
    if ($health.status -eq 'ok' -and (Get-NetTCPConnection -LocalPort 18082 -State Listen).OwningProcess -eq $proc.Id) {
        Write-Output "Ready PID $($proc.Id) logs $log.err.log"
        return
    }
    Start-Sleep -Milliseconds 500
}
if (!$proc.HasExited) { $proc.Kill() }
throw "Startup timed out. Check $log.err.log"
