@echo off
setlocal
cd /d "%~dp0"

python -m pip install -r requirements.txt
python ejecutar_todas_las_pruebas.py

if errorlevel 1 (
    echo.
    echo Una o mas pruebas fallaron. Revise la carpeta resultados.
    pause
    exit /b 1
)

echo.
echo Todas las pruebas fueron superadas.
echo Abra resultados\reporte_pruebas_ecg.html
pause
