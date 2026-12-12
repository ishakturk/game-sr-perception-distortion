@echo off
rem Runs the demo of the talk (#17) with the project's .venv; see demo_plani.md.
rem   demo.cmd        good example (default, also on double-click)
rem   demo.cmd kotu   bad example
rem Needs .venv (CUDA PyTorch, requirements, pip install -e .) and the frames in data\demo
rem (gh release download demo-frames -D data/demo).
setlocal
set "ROOT=%~dp0..\.."
set "FRAME=dynamic_town05_04_00000000"
set "AT=576 640"
if /i "%~1"=="kotu" (
    set "FRAME=dynamic_town05_15_00000050"
    set "AT=576 768"
)
if not exist "%ROOT%\.venv\Scripts\python.exe" (
    echo .venv not found in %ROOT%; see demo_plani.md
    pause
    exit /b 1
)
"%ROOT%\.venv\Scripts\python.exe" "%ROOT%\deliverables\slides\demo.py" ^
    --lr "%ROOT%\data\demo\%FRAME%_lr.png" --hr "%ROOT%\data\demo\%FRAME%_hr.png" ^
    --at %AT% --size 256
if errorlevel 1 pause
