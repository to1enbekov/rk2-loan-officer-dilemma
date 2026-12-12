param([switch]$NoBrowser)
$ErrorActionPreference = 'Stop'
$ProjectRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '..'))
$DemoAddress = 'http://127.0.0.1:8000/defense/'
Set-Location -LiteralPath $ProjectRoot

function Test-DefenseReady {
    try {
        $pageResult = Invoke-WebRequest -UseBasicParsing -Uri ($DemoAddress + 'data.json') -TimeoutSec 3
        $healthResult = Invoke-RestMethod -Uri 'http://127.0.0.1:8000/health' -TimeoutSec 3
        return $pageResult.StatusCode -eq 200 -and $healthResult.model_version -eq 'rk2-v1'
    } catch { return $false }
}

if (Test-DefenseReady) {
    Write-Host 'Defense page is ready. Opening the browser.'
    if (-not $NoBrowser) { Start-Process $DemoAddress }
    exit 0
}

$DockerCommand = Get-Command docker.exe -ErrorAction SilentlyContinue
if ($DockerCommand) {
    & docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        $DockerDesktopPath = 'C:\Program Files\Docker\Docker\Docker Desktop.exe'
        if (Test-Path -LiteralPath $DockerDesktopPath) {
            Write-Host 'Starting Docker Desktop...'
            Start-Process -FilePath $DockerDesktopPath -WindowStyle Hidden
            $DockerDeadline = (Get-Date).AddSeconds(90)
            do {
                Start-Sleep -Seconds 3
                & docker info --format '{{.ServerVersion}}' 2>$null | Out-Null
            } while ($LASTEXITCODE -ne 0 -and (Get-Date) -lt $DockerDeadline)
        }
    }
    if ($LASTEXITCODE -eq 0) {
        $DemoContainer = (& docker ps -a --filter 'name=^/rk2-defense-demo$' --format '{{.Names}}')
        if ($DemoContainer -eq 'rk2-defense-demo') {
            & docker start rk2-defense-demo | Out-Null
        } else {
            & docker image inspect loan-officer-rk2:defense 2>$null | Out-Null
            if ($LASTEXITCODE -ne 0) {
                Write-Host 'Building the demo image. First use requires internet access.'
                & docker build -t loan-officer-rk2:defense .
                if ($LASTEXITCODE -ne 0) { throw 'Docker image build failed.' }
            }
            & docker run -d --name rk2-defense-demo --label 'rk2.project=loan-officer' -p '127.0.0.1:8000:8000' loan-officer-rk2:defense | Out-Null
        }
        if ($LASTEXITCODE -ne 0) { throw 'Could not start the demo container. Check whether port 8000 is occupied.' }
    }
}

if (-not (Test-DefenseReady)) {
    if (-not $DockerCommand -or $LASTEXITCODE -ne 0) {
        $PythonExecutable = Join-Path $ProjectRoot '.venv\Scripts\python.exe'
        if (-not (Test-Path -LiteralPath $PythonExecutable)) {
            Write-Host 'Preparing Python 3.12 runtime. First use requires internet access.'
            & py -3.12 -m venv .venv
            if ($LASTEXITCODE -ne 0) { throw 'Python 3.12 is required when Docker is unavailable.' }
            & $PythonExecutable -m pip install -r requirements-runtime.txt
            if ($LASTEXITCODE -ne 0) { throw 'Dependency installation failed.' }
        }
        $DemoLogDirectory = Join-Path $ProjectRoot '.demo_logs'
        New-Item -ItemType Directory -Path $DemoLogDirectory -Force | Out-Null
        Start-Process -FilePath $PythonExecutable -ArgumentList @('-m','uvicorn','creditlab.api:app','--host','127.0.0.1','--port','8000') -WorkingDirectory $ProjectRoot -WindowStyle Hidden -RedirectStandardOutput (Join-Path $DemoLogDirectory 'server.out.log') -RedirectStandardError (Join-Path $DemoLogDirectory 'server.err.log')
    }
}

$ServerDeadline = (Get-Date).AddSeconds(35)
while (-not (Test-DefenseReady) -and (Get-Date) -lt $ServerDeadline) { Start-Sleep -Seconds 1 }
if (-not (Test-DefenseReady)) { throw 'The demo did not become ready. Check Docker and port 8000.' }
Write-Host 'Ready: http://127.0.0.1:8000/defense/'
if (-not $NoBrowser) { Start-Process $DemoAddress }
