@echo off
REM 水下目标声音分类识别系统环境激活脚本
REM 用法: activate_env.bat
set "CONDA_ENV_PATH=D:\anaconda3\envs\orca_detector"
set "PATH=%CONDA_ENV_PATH%\Library\bin;%PATH%"
set "CUDA_PATH=%CONDA_ENV_PATH%\Library"
echo 水下目标声音分类识别系统环境已激活!
echo Python: %CONDA_ENV_PATH%\python.exe
echo CUDA DLLs: %CONDA_ENV_PATH%\Library\bin
echo.
echo Run: %CONDA_ENV_PATH%\python.exe your_script.py
