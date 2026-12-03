@echo off
cd /d "%~dp0.."
call labeling-env\Scripts\activate
python ai\camera\yolo_phone_camera.py
pause
