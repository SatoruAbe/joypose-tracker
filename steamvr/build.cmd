@echo off
setlocal
pushd "%~dp0"
if not defined VSCMD_ARG_TGT_ARCH call "%ProgramFiles%\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if not exist build mkdir build
if not exist joycon6dof\bin\win64 mkdir joycon6dof\bin\win64
cl /nologo /EHsc /std:c++17 /O2 /MT /LD /Isdk driver.cpp /Fobuild\driver.obj /link /OUT:joycon6dof\bin\win64\driver_joycon6dof.dll /IMPLIB:build\driver.lib
exit /b %errorlevel%
