@echo off
setlocal
cd /d "%~dp0"

rem run.py finds an interpreter with numpy/scipy/Pillow by itself; this only
rem has to find *a* Python to start it with.
where python >nul 2>&1 && (python run.py %* & goto :done)
where py     >nul 2>&1 && (py -3 run.py %* & goto :done)
if exist "%USERPROFILE%\miniconda3\python.exe" ("%USERPROFILE%\miniconda3\python.exe" run.py %* & goto :done)
if exist "%USERPROFILE%\anaconda3\python.exe" ("%USERPROFILE%\anaconda3\python.exe" run.py %* & goto :done)

echo No Python was found on this machine. Install Python 3.10 or newer.
pause
exit /b 9

:done
if errorlevel 1 pause
