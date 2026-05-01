@echo off

echo 开始安装无声手语翻译与交互系统依赖...
echo.

rem 检查Python是否安装
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo 错误：未找到Python。请先安装Python 3.8-3.10版本。
    echo 可以从 https://www.python.org/downloads/ 下载
    pause
    exit /b 1
)

echo Python版本检查通过！
echo.

rem 升级pip
echo 升级pip...
python -m pip install --upgrade pip
if %errorlevel% neq 0 (
    echo 警告：pip升级失败，将继续安装依赖
)
echo.

rem 安装PC端依赖
echo 安装PC端依赖...
python -m pip install -r requirements.txt
if %errorlevel% neq 0 (
    echo 错误：依赖安装失败，请检查网络连接或Python版本
    pause
    exit /b 1
)
echo.

rem 安装PyTorch（CPU版本）
echo 安装PyTorch（CPU版本）...
python -m pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
if %errorlevel% neq 0 (
    echo 警告：PyTorch安装失败，将继续
)
echo.

echo 依赖安装完成！
echo.
echo 系统已准备就绪，可以运行 hand_language.py 启动应用。
echo.
pause
