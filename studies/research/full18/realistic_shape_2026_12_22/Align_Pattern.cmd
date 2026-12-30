@echo off
setlocal
pushd "%~dp0..\..\.." || exit /b 1
python -B -m research.full18.realistic_shape_2026_12_22.viewer %*
if errorlevel 1 pause
popd
endlocal
