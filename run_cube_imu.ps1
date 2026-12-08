param([switch]$Demo, [double]$Seconds = 15)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $cubePython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    $cubeArgs = @('marker_imu_tracker.py', '--seconds', "$Seconds")
    if ($Demo) { $cubeArgs += '--demo' }
    & $cubePython @cubeArgs
    if ($LASTEXITCODE -ne 0) { throw "Tracker exited with code $LASTEXITCODE" }
}
finally { Pop-Location }
