@echo off
setlocal
set "ROOT=%~dp0.."
pushd "%ROOT%"

set "PYTHON="
where py >nul 2>nul
if not errorlevel 1 (
  py -3 -c "import sys; print(sys.version_info >= (3, 11))" 2>nul | findstr /i "True" >nul
  if not errorlevel 1 set "PYTHON=py -3"
)
if not defined PYTHON (
  where python >nul 2>nul
  if not errorlevel 1 (
    python -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 11) else 1)" 2>nul
    if not errorlevel 1 set "PYTHON=python"
  )
)
if not defined PYTHON (
  echo Python 3.11 or newer is required and was not found. Install it from https://www.python.org/downloads/windows/ 1>&2
  echo The Windows py launcher may exist without a registered Python; install Python with the "Add python.exe to PATH" option. 1>&2
  exit /b 1
)

if not exist ".venv-current\Scripts\python.exe" (
  %PYTHON% -m venv ".venv-current"
  if errorlevel 1 exit /b 1
)

".venv-current\Scripts\python.exe" -m ensurepip --upgrade
if errorlevel 1 exit /b 1
".venv-current\Scripts\python.exe" -m pip install --upgrade pip
if errorlevel 1 exit /b 1
".venv-current\Scripts\python.exe" -m pip install .
if errorlevel 1 exit /b 1
if /I "%~1"=="--with-parsers" (
  ".venv-current\Scripts\python.exe" -I -m myagent_mcp install-parsers
  if errorlevel 1 (
    echo Optional JS/TS/Vue setup failed. Python AST and source search are available. 1>&2
    exit /b 1
  )
)

echo.
echo Installed. Next:
echo   scripts\myagent-mcp.cmd --version
echo   scripts\myagent-mcp.cmd ask --workspace C:\path\to\your\repo --question "Where is my_function defined?"
where myagent-mcp >nul 2>nul
if not errorlevel 1 (
  echo   Check the first PATH entry before using the bare command. It may be a different installation.
  where myagent-mcp
)
echo   Optional JS/TS/Vue only: scripts\myagent-mcp.cmd install-parsers
echo   Optional graph: scripts\myagent-mcp.cmd index --workspace C:\path\to\your\repo --resume
popd
exit /b 0
