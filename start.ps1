param([int]$Port = 5190, [switch]$Build)
$ErrorActionPreference = 'Stop'
$labelRoot = $PSScriptRoot
$python = Join-Path $labelRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $python)) {
    throw '缺少本项目 Python 环境，请按 README.md 创建 label\.venv 并安装 backend\requirements.txt。'
}
if ($Build -or -not (Test-Path -LiteralPath (Join-Path $labelRoot 'frontend\dist\index.html'))) {
    Push-Location (Join-Path $labelRoot 'frontend')
    try {
        if (-not (Test-Path -LiteralPath 'node_modules')) {
            & npm.cmd install
            if ($LASTEXITCODE -ne 0) { throw '前端依赖安装失败。' }
        }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw '前端构建失败。' }
    } finally { Pop-Location }
}
$env:PYTHONPATH = Join-Path $labelRoot 'backend'
$env:LABEL_PORT = [string]$Port
Write-Host "煤流邻域精细标注平台：http://127.0.0.1:$Port/"
Write-Host '按 Ctrl+C 停止。已有标注保存在本项目 .local 数据库中。'
& $python -m uvicorn app.main:app --host 127.0.0.1 --port $Port
exit $LASTEXITCODE
