@echo off
setlocal
set "ROOT=%~dp0.."
set "RUNTIME=%ROOT%\.venv-current\Scripts\python.exe"
if not exist "%RUNTIME%" set "RUNTIME=%ROOT%\.venv\Scripts\python.exe"
if not exist "%RUNTIME%" (
  echo The project environment is missing. Run scripts\install.cmd first, then retry. 1>&2
  exit /b 1
)
"%RUNTIME%" -I -m myagent_mcp %*
exit /b %errorlevel%
