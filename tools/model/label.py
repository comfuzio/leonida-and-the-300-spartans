"""Mark the HUD elements in your own recordings, so that the model can learn from the real game.

    python tools/model/label.py <recording>        # a folder name from the Lab, a path, or "latest"

Press the key of a kind, then drag a tight box around every one of them in the picture. Enter saves the picture and
goes on, also when there is nothing to mark: "nothing there" is worth knowing too. N leaves it unlabelled.
The labels go to hud.json in the recording's folder (the format is described in hud.py). Nothing leaves this PC.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
import hud  # noqa: E402  (also makes the app's own files importable)
from footage import FOOTAGE_DIR, Recording, list_recordings  # noqa: E402

KEYS = {"p": "prompt", "a": "A", "b": "B", "x": "X", "y": "Y", "l": "LB", "r": "RB", "k": "LT", "t": "RT", "d": "DPAD",
        "f": "phone", "h": "heart", "o": "padlock", "s": "star", "e": "health"}
WINDOW = "Leonida HUD labels"
ZOOM = 1.5  # the symbols are small


class Marker:
    """The boxes of one picture while they are being drawn. Positions are pixels of the shown picture."""

    def __init__(self, width: int, height: int, boxes: list[hud.Box], kind: str) -> None:
        self.w, self.h, self.boxes, self.kind = width, height, list(boxes), kind
        self.start = self.now = None

    def mouse(self, event, x, y, *_) -> None:
        x, y = min(max(x, 0), self.w), min(max(y, 0), self.h)
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start = self.now = (x, y)
        elif self.start is not None:
            self.now = (x, y)
            if event == cv2.EVENT_LBUTTONUP:
                (x0, x1), (y0, y1) = sorted((self.start[0], x)), sorted((self.start[1], y))
                self.start = None
                if x1 - x0 >= 4 and y1 - y0 >= 4:  # otherwise only a click
                    self.boxes.append(hud.Box(self.kind, 1.0, x0 / self.w, y0 / self.h, x1 / self.w, y1 / self.h))

    def draw(self, picture):
        img = picture.copy()
        for b in self.boxes:
            at = round(b.x0 * self.w), round(b.y0 * self.h)
            cv2.rectangle(img, at, (round(b.x1 * self.w), round(b.y1 * self.h)), (0, 255, 0), 1)
            cv2.putText(img, b.kind, (at[0], max(12, at[1] - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1)
        if self.start is not None:
            cv2.rectangle(img, self.start, self.now, (0, 220, 255), 1)
        return img


def label(folder: Path, again: bool = False) -> int:
    """Go through a recording's pictures. ``again``: also those that have labels. -> how many are labelled now"""
    labels = hud.load_labels(folder)
    samples = [s.id for s in Recording.load(folder).samples if hud.frame_path(folder, s.id).exists()]
    print("Keys: " + "  ".join(f"{k}={v}" for k, v in KEYS.items()))
    print("Enter = save and go on, U = take the last box back, N = leave this one unlabelled, Esc = stop")
    kind = "prompt"
    cv2.namedWindow(WINDOW)
    try:
        for sid in samples:
            if sid in labels and not again:
                continue
            frame = hud.read_frame(folder, sid)
            shown = cv2.resize(frame, None, fx=ZOOM, fy=ZOOM, interpolation=cv2.INTER_CUBIC)
            marker = Marker(shown.shape[1], shown.shape[0], labels.get(sid, []), kind)
            cv2.setMouseCallback(WINDOW, marker.mouse)
            while True:
                cv2.setWindowTitle(WINDOW, f"{sid} of {samples[-1]}: now marking {marker.kind}")
                cv2.imshow(WINDOW, marker.draw(shown))
                code = cv2.waitKey(30)  # also shows the picture and lets the mouse through
                key = chr(code & 255).lower() if code >= 0 else ""
                if key in KEYS:
                    kind = marker.kind = KEYS[key]
                elif key == "u" and marker.boxes:
                    marker.boxes.pop()
                elif key in ("\r", "\n"):
                    labels[sid] = marker.boxes
                    hud.save_labels(folder, labels)  # at once: nothing is lost when the window is closed
                    break
                elif key == "n":
                    break
                elif key == "\x1b" or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    return len(labels)
        return len(labels)
    finally:
        cv2.destroyAllWindows()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Mark HUD elements in a recording")
    ap.add_argument("recording", help='folder name, path or "latest"')
    ap.add_argument("--again", action="store_true", help="also show the pictures that have labels already")
    a = ap.parse_args(argv)
    if a.recording == "latest":
        folder = next(iter(list_recordings()), None)
    else:
        folder = next((f for f in (FOOTAGE_DIR / a.recording, Path(a.recording)) if (f / "meta.json").exists()), None)
    if folder is None:
        raise SystemExit(f"No such recording in {FOOTAGE_DIR}")
    print(f"{label(folder, a.again)} labelled pictures in {folder}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
