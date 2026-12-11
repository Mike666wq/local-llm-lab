@echo off
chcp 65001 >nul
title SlenderEngine Server

rem ============================================================
rem  SlenderEngine launcher for Qwen4-35B-A3B (8 GB VRAM)
rem
rem  Edit the four paths below to match your installation.
rem  Everything else can stay as-is.
rem ============================================================

set "MODEL_DIR=D:\LLM\Golden-Qwen4-8GB"
set "ENGINE_DIR=D:\LLM\Golden-Qwen4-8GB\SlenderEngine"
set "CUDA_DIR=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.5"
set "PRESET=%LOCALAPPDATA%\golden-qwen4-8gb\presets\golden_qwen4_8gb_port8090.json"

set "PORT=8090"
set "LOGFILE=%MODEL_DIR%\slender_srv.log"

rem ------------------------------------------------------------
rem  already running? just report the address
rem ------------------------------------------------------------
curl -s --max-time 3 http://127.0.0.1:%PORT%/v1/status >nul 2>&1
if not errorlevel 1 goto :already

rem ------------------------------------------------------------
rem  port taken by something else?
rem ------------------------------------------------------------
netstat -ano | findstr ":%PORT%" | findstr "LISTENING" >nul 2>&1
if not errorlevel 1 goto :portbusy

rem ------------------------------------------------------------
rem  start
rem ------------------------------------------------------------
echo ============================================================
echo   SlenderEngine - Qwen4-35B-A3B
echo   Model : %MODEL_DIR%
echo   Port  : %PORT%
echo   Log   : %LOGFILE%
echo ============================================================
echo.
echo Loading model (first time ~60s to build pack, then ~20s) ...
echo Logs stream below. Ctrl+C or close this window to stop.
echo.

cd /d "%ENGINE_DIR%" || goto :nodir
set "PATH=%CUDA_DIR%\bin;%PATH%"
set "CUDAToolkit_ROOT=%CUDA_DIR%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
set "PYTHONPATH=%ENGINE_DIR%"

if exist "%PRESET%" goto :withpreset

echo [WARN] preset not found at %PRESET%
echo        falling back to plain CLI args.
echo.
python -m server --host 0.0.0.0 --port %PORT% ^
  --bin-dir "%ENGINE_DIR%\build" ^
  --model "%MODEL_DIR%\Golden-Qwen4-35B-A3B-8GB-Q4.gguf" ^
  --ple "%MODEL_DIR%\engram\Qwen4-35B-A3B-engram-IQ4_NL.gguf_file" ^
  --park ram --max-context 262144 --kv nvfp4 --kv-resident 4096 ^
  --extra-arg=--vram-reserve-mib --extra-arg=1408 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOGFILE%' -Append"
goto :ended

:withpreset
python -m server --host 0.0.0.0 --port %PORT% ^
  --bin-dir "%ENGINE_DIR%\build" ^
  --park ram ^
  --presets-file "%PRESET%" ^
  --preset golden_qwen4_8gb 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOGFILE%' -Append"

:ended
echo.
echo [EXIT] server exited with code %errorlevel%
echo Last 15 log lines:
powershell -NoProfile -Command "Get-Content '%LOGFILE%' -Tail 15 -ErrorAction SilentlyContinue"
echo.
choice /C YN /M "Restart server? (Y=yes, N=close)"
if errorlevel 2 goto :eof
goto :start_again

:start_again
cd /d "%ENGINE_DIR%"
set "PATH=%CUDA_DIR%\bin;%PATH%"
set "PYTHONPATH=%ENGINE_DIR%"
set "PYTHONIOENCODING=utf-8"
set "PYTHONUNBUFFERED=1"
python -m server --host 0.0.0.0 --port %PORT% ^
  --bin-dir "%ENGINE_DIR%\build" --park ram ^
  --presets-file "%PRESET%" --preset golden_qwen4_8gb 2>&1 | powershell -NoProfile -Command "$input | Tee-Object -FilePath '%LOGFILE%' -Append"
goto :ended

:already
echo [OK] Server is already running.
echo      Local : http://127.0.0.1:%PORT%/v1
for /f "tokens=2 delims=:" %%a in ('ipconfig ^| findstr /C:"IPv4"') do echo      LAN   : http://%%a:%PORT%/v1
echo.
pause
exit /b 0

:portbusy
echo [ERROR] Port %PORT% is occupied by another process:
netstat -ano | findstr ":%PORT%" | findstr "LISTENING"
echo.
echo Kill it with:  taskkill /F /PID ^<pid^>
pause
exit /b 1

:nodir
echo [ERROR] Engine directory not found: %ENGINE_DIR%
echo        Edit ENGINE_DIR at the top of this file.
pause
exit /b 1
