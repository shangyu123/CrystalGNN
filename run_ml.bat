@echo off
set CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1
set PATH=%CUDA_PATH%\bin;%CUDA_PATH%\lib;%CUDA_PATH%\lib\x64;D:\Users\anaconda3\envs\ML\Library\bin;%PATH%
set KMP_DUPLICATE_LIB_OK=TRUE
cd /d %~dp0
if "%1"=="train" (
    D:\Users\anaconda3\envs\ML\python.exe scripts\train.py %2 %3 %4 %5 %6 %7 %8 %9
) else if "%1"=="train-evidential" (
    D:\Users\anaconda3\envs\ML\python.exe scripts\train_evidential.py %2 %3 %4 %5 %6 %7 %8 %9
) else if "%1"=="eval-uncertainty" (
    D:\Users\anaconda3\envs\ML\python.exe scripts\evaluate_uncertainty.py %2 %3 %4 %5 %6 %7 %8 %9
) else if "%1"=="predict" (
    D:\Users\anaconda3\envs\ML\python.exe scripts\predict.py %2 %3 %4 %5 %6 %7 %8 %9
) else if "%1"=="demo" (
    D:\Users\anaconda3\envs\ML\python.exe scripts\demo.py %2 %3 %4 %5 %6 %7 %8 %9
) else (
    D:\Users\anaconda3\envs\ML\python.exe %*
)
