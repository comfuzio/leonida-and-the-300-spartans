"""Where Leonida keeps its data (settings live in QSettings; API keys in the OS keyring).

Windows: %LOCALAPPDATA%\\Leonida      Linux: $XDG_DATA_HOME/Leonida (~/.local/share/Leonida)
macOS: ~/Library/Application Support/Leonida
"""

from __future__ import annotations

import os
import sys
from pathlib import Path


def data_dir() -> Path:
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / "Leonida"


DATA_DIR = data_dir()
LOG_DIR = DATA_DIR / "logs"
