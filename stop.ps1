$ErrorActionPreference = 'Stop'
$pidFile = Join-Path $PSScriptRoot '.local\server.pid'
if (-not (Test-Path -LiteralPath $pidFile)) {
    Write-Host '没有后台启动记录；若在终端启动，请在该终端按 Ctrl+C。'
    exit 0
}
$serverProcessId = [int](Get-Content -LiteralPath $pidFile -Raw).Trim()
$serverProcess = Get-Process -Id $serverProcessId -ErrorAction SilentlyContinue
if (-not $serverProcess) { Write-Host '后台服务已停止。'; exit 0 }
$expectedPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
$recordTime = (Get-Item -LiteralPath $pidFile).LastWriteTime
if ($serverProcess.Path -ne $expectedPython -or [Math]::Abs(($serverProcess.StartTime - $recordTime).TotalSeconds) -gt 10) {
    throw '记录的 PID 已不属于本项目服务，未停止其他进程。'
}
Stop-Process -Id $serverProcessId
Write-Host '本项目后台服务已停止。'
