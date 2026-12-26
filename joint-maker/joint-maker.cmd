@echo off
rem Starts Joint Maker with the environment in .venv beside this file, or with the Python on the path.
set "PY=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=pythonw"
start "" "%PY%" -B "%~dp0main.py" %*
