param(
    [double]$MarkerMm = 25,
    [string]$Source = '0',
    [switch]$Demo
)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    $markerPython = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
    if (-not (Test-Path -LiteralPath $markerPython)) {
        throw 'Run setup.ps1 first to create the Python environment.'
    }
    $markerLog = Join-Path $PSScriptRoot ('recordings\marker-' + (Get-Date -Format 'yyyyMMdd-HHmmss-fff') + '.csv')
    $markerArgs = @('marker_tracker.py', '--source', $Source, '--marker-mm', "$MarkerMm", '--csv', $markerLog)
    if ($Demo) { $markerArgs += '--demo' }
    & $markerPython @markerArgs
    if ($LASTEXITCODE -ne 0) { throw "Marker tracker exited with code $LASTEXITCODE" }
}
finally {
    Pop-Location
}
