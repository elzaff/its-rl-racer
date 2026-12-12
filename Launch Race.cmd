@echo off
setlocal
title ITS Circuit - V1.5 Race Control
pushd "%~dp0" || exit /b 1
echo Building ITS Racer in Ubuntu 24.04...
wsl.exe -d Ubuntu-24.04 -- bash --noprofile --norc -ec "source /opt/ros/jazzy/setup.bash && colcon --log-base ../its-racer-runtime/log build --base-paths src --build-base ../its-racer-runtime/build --install-base ../its-racer-runtime/install --event-handlers status- terminal_title- && python3 -c 'import tkinter'"
if not errorlevel 1 powershell.exe -NoProfile -Command "$ErrorActionPreference = 'Stop'; $q = [string][char]34; $linux = 'source /opt/ros/jazzy/setup.bash && source ../its-racer-runtime/install/setup.bash && exec ros2 run its_racer terminal >../its-racer-runtime/panel.log 2>&1'; Start-Process -FilePath wsl.exe -WindowStyle Hidden -WorkingDirectory (Get-Location).Path -ArgumentList ('-d Ubuntu-24.04 -- bash --noprofile --norc -ec ' + $q + $linux + $q)"
set "status=%errorlevel%"
if not "%status%"=="0" (
    echo Check the output above for the launcher error.
    pause
)
popd
exit /b %status%
