"""Under Xvfb: open a window titled like chiaki-ng showing a known colour, then make sure Leonida's
Linux capture finds it, copies its pixels and starts the F12 listener."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QLabel

import capture

app = QApplication([])
win = QLabel("game")
win.setWindowTitle("chiaki-ng | Stream test")
win.setStyleSheet("background: rgb(30, 160, 220);")
win.resize(800, 450)
win.move(100, 80)
win.show()
for _ in range(30):  # let the (window-manager-less) X server map it
    app.processEvents()
    time.sleep(0.05)

wins = capture.list_windows()
print("windows:", [w.title for w in wins])
assert any("chiaki-ng" in w.title for w in wins), "window not listed - no _NET_CLIENT_LIST without a WM?"

cap = capture.WindowCapture(("chiaki-ng",), auto_crop=False)
frame = None
for _ in range(20):
    frame = cap.grab()
    app.processEvents()
    if frame is not None:
        break
    time.sleep(0.1)
assert frame is not None, "no frame"
b, g, r = (int(v) for v in frame[frame.shape[0] // 2, frame.shape[1] // 4])
print("frame", frame.shape, "via", cap.backend, "pixel BGR", (b, g, r))
assert abs(r - 30) < 25 and abs(g - 160) < 25 and abs(b - 220) < 25, "copied pixels are not the window's"
cap.close()

hk = capture.GlobalHotkey(lambda: None)
print("global F12 listener:", hk.start())
hk.stop()
print("X11 CHECK PASSED")
