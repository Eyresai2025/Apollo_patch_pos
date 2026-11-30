@echo off
title Apollo GUI Application

echo ==========================================
echo Starting Apollo GUI Application
echo ==========================================

set "PROJECT_DIR=D:\Apollo_patch_pos"
set "VENV_DIR=D:\Apollo_patch_pos\env"

echo.
echo Project directory:
echo %PROJECT_DIR%

echo.
echo Virtual environment:
echo %VENV_DIR%

if not exist "%PROJECT_DIR%" (
    echo.
    echo ERROR: Project directory not found:
    echo %PROJECT_DIR%
    echo.
    pause
    exit /b 1
)

if not exist "%VENV_DIR%\Scripts\activate.bat" (
    echo.
    echo ERROR: Python virtual environment not found:
    echo %VENV_DIR%
    echo.
    echo Expected file:
    echo %VENV_DIR%\Scripts\activate.bat
    echo.
    pause
    exit /b 1
)

echo.
echo Activating virtual environment...
call "%VENV_DIR%\Scripts\activate.bat"

if errorlevel 1 (
    echo.
    echo ERROR: Failed to activate virtual environment.
    echo.
    pause
    exit /b 1
)

echo.
echo Changing directory to project...
cd /d "%PROJECT_DIR%"

if errorlevel 1 (
    echo.
    echo ERROR: Failed to change directory to:
    echo %PROJECT_DIR%
    echo.
    pause
    exit /b 1
)

if not exist "%PROJECT_DIR%\GUI.py" (
    echo.
    echo ERROR: GUI.py not found:
    echo %PROJECT_DIR%\GUI.py
    echo.
    pause
    exit /b 1
)

echo.
echo Python executable:
where python

echo.
python --version

echo.
echo ==========================================
echo Running GUI.py...
echo ==========================================
echo.

python GUI.py

set "APP_EXIT_CODE=%ERRORLEVEL%"

echo.
echo ==========================================
echo Apollo GUI closed.
echo Exit code: %APP_EXIT_CODE%
echo Console kept open for logs.
echo ==========================================
echo.

pause
exit /b %APP_EXIT_CODE%
