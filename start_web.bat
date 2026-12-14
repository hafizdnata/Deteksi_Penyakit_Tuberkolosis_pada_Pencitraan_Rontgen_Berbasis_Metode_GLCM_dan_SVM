@echo off
cd /d "%~dp0"
echo Menjalankan server Deteksi TBC (UNAIR - FTMM - TRKB)...
echo Buka browser di: http://127.0.0.1:5000
start "" http://127.0.0.1:5000
"C:\Users\LENOVO\AppData\Local\Programs\Python\Python311\python.exe" app.py
pause
