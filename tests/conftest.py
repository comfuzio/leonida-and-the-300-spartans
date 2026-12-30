import os
import sys
import tempfile
from pathlib import Path

# Tests never write into the player's own folder. Several run at the same time (pytest -n auto): each worker has its own.
_own = Path(tempfile.gettempdir()) / "leonida-tests" / os.environ.get("PYTEST_XDIST_WORKER", "alone")
_own.mkdir(parents=True, exist_ok=True)
os.environ["LOCALAPPDATA"] = os.environ["XDG_DATA_HOME"] = str(_own)
if "PYTEST_XDIST_WORKER" in os.environ:  # the workers share the processors; OpenCV would take them all, each time
    os.environ.setdefault("OPENCV_FOR_THREADS_NUM", "2")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if sys.platform == "win32":  # without a screen Qt finds no fonts by itself, and every text is far too wide
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts"))
