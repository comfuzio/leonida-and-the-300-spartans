"""Version and project information shown in the About box and used by the updater.

Bump ``__version__`` and add a CHANGELOG.md entry for every release; tag the release ``v<version>``
on GitHub so the updater finds it.
"""

__version__ = "0.4.0"

APP_NAME = "Leonida Autopilot"
AUTHOR = "comfuzio"
AUTHOR_URL = "https://comfuzio.eu"
AUTHOR_GITHUB = "https://github.com/comfuzio"
REPO = "comfuzio/leonida-and-the-300-spartans"
REPO_URL = f"https://github.com/{REPO}"
LICENSE = "MIT"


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
