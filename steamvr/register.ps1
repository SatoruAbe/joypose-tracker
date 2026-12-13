param([switch]$Remove, [string]$SteamVR = "${env:ProgramFiles(x86)}\Steam\steamapps\common\SteamVR")
$tool = Join-Path $SteamVR 'bin\win64\vrpathreg.exe'
$driver = Join-Path $PSScriptRoot 'joycon6dof'
if (!(Test-Path "$driver\bin\win64\driver_joycon6dof.dll")) { throw 'Run build.cmd first.' }
$action = if ($Remove) { 'removedriver' } else { 'adddriver' }
& $tool $action $driver
exit $LASTEXITCODE
