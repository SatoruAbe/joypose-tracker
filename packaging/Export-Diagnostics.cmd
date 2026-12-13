@echo off
setlocal
powershell.exe -NoProfile -Command "$ErrorActionPreference='Stop'; $logs=Join-Path $env:LOCALAPPDATA 'JoyPoseTracker/logs'; $files=@(Get-ChildItem -LiteralPath $logs -File -ErrorAction SilentlyContinue | Where-Object Name -match '^session-\d{8}T\d{12}Z-\d+\.jsonl(\.1)?$'); if (!$files.Count) { Write-Host 'No tracker logs found. Run the tracker first.'; exit 1 }; $zip=Join-Path ([Environment]::GetFolderPath('DesktopDirectory')) ('JoyPose-Diagnostics-'+(Get-Date -Format yyyyMMdd-HHmmssfff)+'.zip'); Compress-Archive -LiteralPath $files.FullName -DestinationPath $zip; Write-Host $zip"
set "result=%errorlevel%"
pause
exit /b %result%
