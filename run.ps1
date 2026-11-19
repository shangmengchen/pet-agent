$ErrorActionPreference = 'Stop'

$projectRoot = $PSScriptRoot
$env:TEMP = Join-Path $projectRoot '.runtime\tmp'
$env:TMP = $env:TEMP
$env:YOLO_CONFIG_DIR = Join-Path $projectRoot '.runtime\ultralytics'
$env:OLLAMA_HOST = '127.0.0.1:11435'
$env:OLLAMA_MODELS = 'D:\AI_Models'

New-Item -ItemType Directory -Force $env:TEMP, $env:YOLO_CONFIG_DIR, $env:OLLAMA_MODELS | Out-Null

try {
    Invoke-RestMethod 'http://127.0.0.1:11435/api/version' -TimeoutSec 2 | Out-Null
} catch {
    $ollama = (Get-Command ollama -ErrorAction Stop).Source
    Start-Process -FilePath $ollama -ArgumentList 'serve' -WindowStyle Hidden | Out-Null
    $ready = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Seconds 1
        try {
            Invoke-RestMethod 'http://127.0.0.1:11435/api/version' -TimeoutSec 2 | Out-Null
            $ready = $true
            break
        } catch { }
    }
    if (-not $ready) { throw 'Ollama failed to start on 127.0.0.1:11435' }
}

$python = Join-Path $projectRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "Python environment not found: $python" }

Push-Location $projectRoot
try {
    & $python 'main.py' @args
    exit $LASTEXITCODE
} finally {
    Pop-Location
}
