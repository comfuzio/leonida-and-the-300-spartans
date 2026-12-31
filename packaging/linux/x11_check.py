"""Under Xvfb: open a window titled like chiaki-ng showing a known colour, then make sure Leonida's
Linux capture finds it, reads its pixels, also when it is covered, and starts the F12 listener."""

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
assert cap.backend == "X11 window", "the window itself could not be read, only the screen"

cover = QLabel("cover")  # another window in front: on Wayland, and with a covered window, the screen does not show it
cover.setStyleSheet("background: rgb(200, 20, 20);")
cover.setGeometry(60, 40, 900, 560)
cover.show()
cover.raise_()
win.resize(640, 360)  # and it gets another size meanwhile
for _ in range(20):
    app.processEvents()
    time.sleep(0.05)
frame = cap.grab()
assert frame is not None and frame.shape[:2] == (360, 640), "another size was not noticed"
b, g, r = (int(v) for v in frame[frame.shape[0] // 2, frame.shape[1] // 4])
print("covered", frame.shape, "pixel BGR", (b, g, r))
assert abs(r - 30) < 25 and abs(g - 160) < 25 and abs(b - 220) < 25, "the window in front was copied"
taken, t0 = set(), time.monotonic()
while time.monotonic() - t0 < 2:
    cap.grab()
    taken.add(cap.frame_t)
    time.sleep(0.004)
print(f"{len(taken) / 2:.0f} pictures per second")
cap.close()

hk = capture.GlobalHotkey(lambda: None)
print("global F12 listener:", hk.start())
hk.stop()
print("X11 CHECK PASSED")
