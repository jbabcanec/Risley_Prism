@echo off
setlocal
pushd "%~dp0..\..\.." || exit /b 1
python -B -m research.full18.blind_shape_2026_12_22.see %*
if errorlevel 1 pause
popd
endlocal
