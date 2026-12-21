@echo off
cd /d "%~dp0"
set /p CSV=Drag a CSV file here and press Enter: 
python predict.py --csv %CSV%
pause
