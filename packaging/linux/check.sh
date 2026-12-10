#!/bin/sh
# Runs inside packaging/linux/Dockerfile: unit tests, a real X11 capture check, then the PyInstaller
# build whose self-test runs on the virtual X display (so the X11 parts are really loaded).
set -e
echo "== unit tests"
QT_QPA_PLATFORM=offscreen python -m pytest -q

Xvfb :99 -screen 0 1280x720x24 >/dev/null 2>&1 &
XVFB=$!
trap 'kill $XVFB 2>/dev/null' EXIT
sleep 1
export DISPLAY=:99 QT_QPA_PLATFORM=xcb

echo "== X11 capture check (Xvfb)"
python packaging/linux/x11_check.py

echo "== build"
python build.py
ls -la dist/
