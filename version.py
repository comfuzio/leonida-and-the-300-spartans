"""Version and project information shown in the About box and used by the updater.

Bump ``__version__`` and add a CHANGELOG.md entry for every release; tag the release ``v<version>``
on GitHub so the updater finds it.
"""

__version__ = "0.6.1"

APP_NAME = "Leonida Autopilot"
AUTHOR = "comfuzio"
AUTHOR_URL = "https://comfuzio.eu"
AUTHOR_GITHUB = "https://github.com/comfuzio"
REPO = "comfuzio/leonida-and-the-300-spartans"
REPO_URL = f"https://github.com/{REPO}"
LICENSE = "MIT"


def platform_tag() -> tuple[str, str]:
    """('windows', 'x64') / ('windows', 'arm64') / ('linux', 'x64') ..."""
    import platform
    import sys
    os_name = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    cpu = "arm64" if platform.machine().lower() in ("arm64", "aarch64") else "x64"
    return os_name, cpu


def asset_name(version: str = __version__, os_name: str | None = None, cpu: str | None = None) -> str:
    """Release asset file name of a packaged build, e.g. Leonida-0.4.1-windows-x64.zip or
    Leonida-0.5.0-linux-x64.tar.gz (tar keeps the executable bit, zip does not)."""
    d_os, d_cpu = platform_tag()
    os_name = os_name or d_os
    ext = "zip" if os_name == "windows" else "tar.gz"
    return f"Leonida-{version}-{os_name}-{cpu or d_cpu}.{ext}"


def exe_name() -> str:
    """File name of the packaged program."""
    import sys
    return "Leonida.exe" if sys.platform == "win32" else "Leonida"


def parse_version(text: str) -> tuple[int, ...]:
    """'v0.4.0' / '0.4' / '1.2.3-beta' -> (0, 4, 0) / (0, 4, 0) / (1, 2, 3). Unparseable -> (0,)."""
    import re
    m = re.match(r"\s*v?(\d+(?:\.\d+)*)", text or "")
    if not m:
        return (0,)
    parts = [int(p) for p in m.group(1).split(".")]
    while len(parts) < 3:
        parts.append(0)
    return tuple(parts)


def is_newer(candidate: str, current: str = __version__) -> bool:
    return parse_version(candidate) > parse_version(current)
