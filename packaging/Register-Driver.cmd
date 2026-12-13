@echo off
setlocal
pushd "%~dp0"
powershell -NoProfile -Command "$paths = Get-Content -Raw -LiteralPath (Join-Path $env:LOCALAPPDATA 'openvr/openvrpaths.vrpath') | ConvertFrom-Json; $tool = Join-Path $paths.runtime[0] 'bin/win64/vrpathreg.exe'; & $tool adddriver (Resolve-Path 'steamvr/joycon6dof').Path; exit $LASTEXITCODE"
if errorlevel 1 (echo Registration failed. Start SteamVR once, close it and retry.) else (echo Driver registered. Restart SteamVR.)
pause
