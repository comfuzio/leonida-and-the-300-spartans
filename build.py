"""Build a portable Leonida for this machine (Windows or Linux, x64 or ARM64) with PyInstaller.

    python -m pip install -U -r requirements-dev.txt
    python build.py            # build + self-test + package
    python build.py --no-test  # skip the self-test

Output: dist/Leonida/ (Leonida.exe or Leonida) and dist/Leonida-<version>-<os>-<arch>.zip (Windows) or
.tar.gz (Linux, keeps the executable bit), the file attached to GitHub releases. The updater looks for
that exact asset name. Without a display (CI, containers) the self-test uses Qt's offscreen platform.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from version import __version__, asset_name, exe_name  # noqa: E402

DIST = ROOT / "dist"
BUILD = ROOT / "build"
ICON = ROOT / "assets" / "leonida.ico"


def make_icon() -> None:
    """Teal dot on the app's dark background (same as the header)."""
    if ICON.exists():
        return
    from PIL import Image, ImageDraw
    ICON.parent.mkdir(exist_ok=True)
    img = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)
    d.rounded_rectangle((8, 8, 248, 248), radius=56, fill=(11, 13, 18, 255), outline=(37, 43, 55, 255), width=6)
    d.ellipse((70, 70, 186, 186), fill=(45, 212, 191, 255))
    img.save(ICON, sizes=[(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)])


def pyinstaller() -> Path:
    import PyInstaller.__main__
    sep = os.pathsep
    args = [
        str(ROOT / "app.py"), "--name", "Leonida", "--windowed", "--onedir", "--noconfirm", "--clean",
        "--distpath", str(DIST), "--workpath", str(BUILD), "--specpath", str(BUILD),
        "--icon", str(ICON),
        "--collect-all", "vgamepad",  # ViGEmClient.dll / Linux uinput backend
        "--collect-all", "sdl2dll",  # SDL2 library for the co-pilot (reads the player's own controller)
        "--collect-submodules", "sdl2",
        "--collect-submodules", "google.genai",
        "--collect-submodules", "keyring.backends",
        "--copy-metadata", "keyring", "--copy-metadata", "anthropic", "--copy-metadata", "openai",
        "--copy-metadata", "google-genai", "--copy-metadata", "pydantic",
        "--exclude-module", "pytest", "--exclude-module", "tkinter", "--exclude-module", "google.genai.tests",
        "--exclude-module", "PyInstaller",
    ]
    if sys.platform == "win32":
        args += ["--collect-all", "windows_capture"]
    else:  # loaded dynamically at run time
        args += ["--collect-submodules", "Xlib", "--collect-submodules", "libevdev"]
        # pynput picks its backend when imported and refuses to import without a display, so name the
        # X11 backend explicitly instead of collecting submodules.
        for mod in ("pynput.keyboard._xorg", "pynput.mouse._xorg", "pynput._util.xorg", "pynput._util.xorg_keysyms"):
            args += ["--hidden-import", mod]
    for qt in ("QtQml", "QtQuick", "QtQuickWidgets", "QtPdf", "QtPdfWidgets", "QtWebEngineCore",
               "QtWebEngineWidgets", "QtWebChannel", "QtMultimedia", "Qt3DCore", "QtCharts", "QtSql", "QtTest"):
        args += ["--exclude-module", f"PySide6.{qt}"]
    for name in ("README.md", "LICENSE", "CHANGELOG.md"):
        args += ["--add-data", f"{ROOT / name}{sep}."]
    for name in ("leonida.ico", "arrow_down.png", "arrow_down_off.png", "gta_vi_places.json", "gta_vi_criminal_profile.json", "gta_vi_hunting.json", "yolox_nano.onnx", "yolox_LICENSE.txt"):
        args += ["--add-data", f"{ROOT / 'assets' / name}{sep}assets"]
    PyInstaller.__main__.run(args)
    exe = DIST / "Leonida" / exe_name()
    if not exe.exists():
        raise SystemExit(f"Build failed: {exe_name()} not found")
    return exe


# Bundled by the hooks but never used by Leonida; the self-test runs after pruning, so a wrong entry
# here fails the build instead of shipping.
PRUNE = (
    "_internal/cv2/opencv_videoio_ffmpeg*.dll",  # video-file decoding; capture uses MSMF inside cv2.pyd
    "_internal/PySide6/opengl32sw.dll",  # software OpenGL fallback; widgets do not use OpenGL
    "_internal/PySide6/Qt6Quick*.dll", "_internal/PySide6/Qt6Qml*.dll", "_internal/PySide6/Qt6Pdf*.dll",
    "_internal/PySide6/Qt6VirtualKeyboard*.dll", "_internal/PySide6/qml",
    "_internal/PySide6/translations",
    # Linux wheel layout (PySide6/Qt/lib, PySide6/Qt/qml, ...)
    "_internal/**/libQt6Quick*.so*", "_internal/**/libQt6Qml*.so*", "_internal/**/libQt6Pdf*.so*",
    "_internal/**/libQt6VirtualKeyboard*.so*", "_internal/PySide6/Qt/qml", "_internal/PySide6/Qt/translations",
)


def prune(folder: Path) -> int:
    freed = 0
    for pattern in PRUNE:
        for p in list(folder.glob(pattern)):
            if not p.exists():
                continue
            if p.is_dir():
                freed += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
                shutil.rmtree(p)
            else:
                freed += p.stat().st_size
                p.unlink()
    print(f"Pruned {freed / 1e6:.0f} MB of unused files")
    return freed


def self_test(exe: Path) -> bool:
    from paths import LOG_DIR
    report = LOG_DIR / "self-test.json"
    report.unlink(missing_ok=True)
    print(f"Self-test: {exe} --self-test")
    env = dict(os.environ)
    if sys.platform != "win32" and not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY"):
        env["QT_QPA_PLATFORM"] = "offscreen"  # headless CI / container
    code = subprocess.run([str(exe), "--self-test"], timeout=180, env=env).returncode
    if not report.exists():
        print("Self-test wrote no report (the app did not start)")
        return False
    data = json.loads(report.read_text(encoding="utf-8"))
    for k, v in data["results"].items():
        print(f"  {'OK ' if v.startswith('ok') else 'BAD'} {k}: {v}")
    ok = code == 0 and data.get("frozen") is True and data.get("version") == __version__
    print("Self-test " + ("PASSED" if ok else f"FAILED (exit {code})"))
    return ok


def package() -> Path:
    out = DIST / asset_name()
    out.unlink(missing_ok=True)
    folder = DIST / "Leonida"
    if out.suffix == ".zip":
        with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for p in sorted(folder.rglob("*")):
                if p.is_file():
                    zf.write(p, Path("Leonida") / p.relative_to(folder))
    else:
        import tarfile
        with tarfile.open(out, "w:gz", compresslevel=9) as tf:
            tf.add(folder, arcname="Leonida")
    print(f"Package: {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return out


def main() -> int:
    if sys.platform not in ("win32", "linux"):
        raise SystemExit("Leonida builds for Windows and Linux only (no virtual gamepad on macOS yet).")
    make_icon()
    shutil.rmtree(DIST / "Leonida", ignore_errors=True)
    exe = pyinstaller()
    prune(exe.parent)
    if "--no-test" not in sys.argv and not self_test(exe):
        return 1
    package()
    return 0


if __name__ == "__main__":
    sys.exit(main())
