# Linux test/build environment for Leonida.
#   docker build -f packaging/linux/Dockerfile -t leonida-linux .
#   docker run --rm leonida-linux                      # tests + X11 capture check + build + self-test
#   docker run --rm -v "$PWD/dist:/src/dist" leonida-linux   # ...and keep the built package
# Release builds come from CI on an older distro (wider glibc compatibility); this image is for testing.
FROM python:3.15-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
        binutils git gcc libc6-dev linux-libc-dev libevdev2 libgl1 libegl1 libglib2.0-0 libfontconfig1 libdbus-1-3 libxkbcommon0 \
        libxkbcommon-x11-0 libx11-xcb1 libxcb-cursor0 libxcb-icccm4 libxcb-image0 libxcb-keysyms1 \
        libxcb-randr0 libxcb-render-util0 libxcb-shape0 libxcb-xinerama0 libxcb-xkb1 libxcb-xfixes0 \
        xvfb xauth x11-utils \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY requirements.txt requirements-dev.txt ./
RUN pip install --no-cache-dir -r requirements-dev.txt
COPY . .
CMD ["sh", "packaging/linux/check.sh"]
