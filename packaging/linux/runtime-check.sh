#!/bin/sh
# Clean-system check of a packaged Linux build (no Python, no pip): which system libraries are
# missing, then the self-test on a virtual X display.
#   docker run --rm -v "$PWD/dist:/dist:ro" -v "$PWD/packaging/linux:/p:ro" debian:trixie-slim sh /p/runtime-check.sh
set -e
apt-get update -qq
# What a desktop already has; listed in the README for minimal installs.
apt-get install -y -qq --no-install-recommends libgl1 libegl1 libfontconfig1 libdbus-1-3 libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libevdev2 xvfb >/dev/null
mkdir -p /opt && tar -xzf /dist/Leonida-*-linux-*.tar.gz -C /opt
echo "== missing libraries (should be none):"
find /opt/Leonida -name '*.so*' -o -name Leonida -type f | xargs ldd 2>/dev/null | grep 'not found' | sort -u || true
Xvfb :99 -screen 0 1280x720x24 >/dev/null 2>&1 &
sleep 1
DISPLAY=:99 /opt/Leonida/Leonida --self-test || true
cat "${XDG_DATA_HOME:-$HOME/.local/share}/Leonida/logs/self-test.json"
