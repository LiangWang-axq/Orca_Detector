@echo off
REM 水下目标声音分类识别系统 - 本地训练/推理运行脚本
REM 自动设置 CUDA PATH 并运行 Python 命令

set "CONDA_ENV=D:\anaconda3\envs\orca_detector"
set "PATH=%CONDA_ENV%\Library\bin;%PATH%"

"%CONDA_ENV%\python.exe" %*
