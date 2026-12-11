"""Version and project information shown in the About box and used by the updater.

Bump ``__version__`` and add a CHANGELOG.md entry for every release; tag the release ``v<version>``
on GitHub so the updater finds it. A test build is a GitHub *pre-release* tagged like ``v0.6.2-beta.1``
(with ``__version__ = "0.6.2-beta.1"``); only people who ticked "Include test builds" are offered it.
"""

__version__ = "0.6.2-beta.1"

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


_PRE_RANK = {"dev": 0, "alpha": 1, "a": 1, "beta": 2, "b": 2, "rc": 3, "pre": 3}


def version_key(text: str) -> tuple[int, ...]:
    """Sort key that knows test builds: 0.6.2-alpha.1 < 0.6.2-beta.1 < 0.6.2-beta.2 < 0.6.2-rc.1 < 0.6.2.
    A suffix that is not a known test label (e.g. '+local') counts as the final version."""
    import re
    nums = parse_version(text)
    rest = re.sub(r"^\s*v?\d+(?:\.\d+)*", "", text or "").lower()
    m = re.match(r"[-.]?(dev|alpha|beta|rc|pre|a|b)(?![a-z])\.?(\d*)", rest)
    if not m:
        return nums + (9, 0)
    return nums + (_PRE_RANK[m.group(1)], int(m.group(2) or 0))


def is_prerelease(text: str) -> bool:
    """True for a test build version such as 0.6.2-beta.1."""
    return version_key(text)[-2] != 9


def is_newer(candidate: str, current: str = __version__) -> bool:
    return version_key(candidate) > version_key(current)
