"""Leonida's own recognition model for the game's HUD: what it knows, how labels are stored, how it is read.

Label format. The labels of a recording (see footage.py) are in hud.json, next to labels.json in its folder:

    {"12": [{"kind": "heart", "box": [0.412, 0.310, 0.431, 0.342]}], "13": []}

"12" is the number of the sample, so its picture is frames/000012.jpg. A box is left, top, right, bottom as
fractions of the picture's width and height, tight around what is visible. As in labels.json, a picture that is
missing was not labelled and is not used, and an empty list means "looked at it, there is nothing". A labelled
picture must have ALL its elements labelled: whatever is left out teaches the model to overlook it. Drawn
pictures written by generate.py are stored the same way. label.py is the tool to mark real ones.

This file needs only what the app already has (numpy and OpenCV), no training framework.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from traffic import Box  # noqa: E402

KINDS = (
    "prompt",  # a button and the words next to it, together
    "A", "B", "X", "Y", "LB", "RB", "LT", "RT", "DPAD",  # the button alone, by its pad name: A = Cross, LB = L1 ...
    "phone",  # the whole phone in the hand or on the screen
    "heart",
    "padlock",
    "star",  # one wanted star that is lit; dark or empty ones are not labelled
    "health",  # the whole health bar, also its empty part
)
WIDE = {"prompt", "phone", "health"}  # these get box numbers of their own: a prompt lies around its button

INPUT_W, INPUT_H = 640, 384  # the picture is stretched to this
STRIDE = 8  # one cell of the answer covers so many pixels
GRID_W, GRID_H = INPUT_W // STRIDE, INPUT_H // STRIDE
N = len(KINDS)
CHANNELS = N + 8  # one score per kind, then box numbers for the small kinds (4) and for the wide ones (4)
THRESHOLD = 0.4
SAME = 0.5  # boxes that share this much (common area / whole area) are the same thing

LABEL_FILE = "hud.json"


# ------------------------------------------------------------------- labels
def load_labels(folder: Path) -> dict[int, list[Box]]:
    """The labelled pictures of a recording. Wrong labels raise an error: they would spoil the training."""
    path = Path(folder) / LABEL_FILE
    if not path.exists():
        return {}
    result = {}
    for sid, items in json.loads(path.read_text(encoding="utf-8")).items():
        boxes = []
        for item in items:
            kind, box = item["kind"], [float(v) for v in item["box"]]
            if kind not in KINDS:
                raise ValueError(f"{path}, picture {sid}: unknown kind {kind!r}")
            if len(box) != 4 or not (0 <= box[0] < box[2] <= 1 and 0 <= box[1] < box[3] <= 1):
                raise ValueError(f"{path}, picture {sid}: {kind} has a wrong box {box}")
            boxes.append(Box(kind, 1.0, *box))
        result[int(sid)] = boxes
    return result


def save_labels(folder: Path, labels: dict[int, list[Box]]) -> None:
    data = {str(sid): [{"kind": b.kind, "box": [round(float(v), 4) for v in b[2:]]} for b in boxes]
            for sid, boxes in sorted(labels.items())}
    path = Path(folder) / LABEL_FILE
    new = path.with_suffix(".new")  # a crash while writing must not cost the labels made so far
    new.write_text(json.dumps(data, indent=1), encoding="utf-8")
    new.replace(path)


def frame_path(folder: Path, sid: int) -> Path:
    return Path(folder) / "frames" / f"{sid:06d}.jpg"


def read_frame(folder: Path, sid: int) -> np.ndarray:
    # imdecode, because imread cannot open every path on Windows
    frame = cv2.imdecode(np.frombuffer(frame_path(folder, sid).read_bytes(), np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError(f"{frame_path(folder, sid)} is not a picture")
    return frame


# -------------------------------------------------------- pictures and boxes <-> the model's numbers
def to_input(frame: np.ndarray) -> np.ndarray:
    return cv2.dnn.blobFromImage(frame, 1 / 255, (INPUT_W, INPUT_H))  # BGR as it is; 1 x 3 x height x width


def encode(boxes: list[Box]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What the model should answer -> (answer, care, near). ``answer`` has CHANNELS x GRID_H x GRID_W numbers.
    ``care`` is 0 where a score does not matter: next to a middle, as the neighbour cell sees the same thing.
    ``near`` (2 x GRID_H x GRID_W, small and wide kinds) is 1 where the box numbers count."""
    answer = np.zeros((CHANNELS, GRID_H, GRID_W), np.float32)
    care = np.ones((N, GRID_H, GRID_W), np.float32)
    near = np.zeros((2, GRID_H, GRID_W), np.float32)
    closest = np.full((2, GRID_H, GRID_W), np.inf)
    middles = []
    for b in boxes:
        k, wide = KINDS.index(b.kind), int(b.kind in WIDE)
        cx, cy = (b.x0 + b.x1) / 2 * GRID_W, (b.y0 + b.y1) / 2 * GRID_H
        gx, gy = min(GRID_W - 1, int(cx)), min(GRID_H - 1, int(cy))
        size = np.log(max(0.05, (b.x1 - b.x0) * GRID_W)), np.log(max(0.05, (b.y1 - b.y0) * GRID_H))
        for y in range(max(0, gy - 1), min(GRID_H, gy + 2)):
            for x in range(max(0, gx - 1), min(GRID_W, gx + 2)):
                care[k, y, x] = 0
                dx, dy = cx - x - 0.5, cy - y - 0.5
                if dx * dx + dy * dy < closest[wide, y, x]:
                    closest[wide, y, x] = dx * dx + dy * dy
                    near[wide, y, x] = 1
                    answer[N + 4 * wide:N + 4 * wide + 4, y, x] = dx, dy, *size
        middles.append((k, gy, gx))
    for at in middles:  # last, so that a neighbour (the next star) cannot switch it off
        answer[at] = care[at] = 1
    return answer, care, near


def decode(answer: np.ndarray, threshold: float = THRESHOLD) -> list[Box]:
    """The model's numbers -> boxes, the surest first."""
    answer = answer.reshape(CHANNELS, GRID_H, GRID_W)
    kind, y, x = np.nonzero(answer[:N] > threshold)
    if not len(kind):
        return []
    score = answer[kind, y, x]
    first = N + 4 * np.isin(kind, [KINDS.index(k) for k in WIDE])
    dx, dy, lw, lh = (answer[first + i, y, x] for i in range(4))
    w, h = np.exp(np.minimum(lw, 6)) / GRID_W, np.exp(np.minimum(lh, 6)) / GRID_H
    left, top = (x + 0.5 + dx) / GRID_W - w / 2, (y + 0.5 + dy) / GRID_H - h / 2
    result = []
    for i in np.argsort(-score):
        b = Box(KINDS[kind[i]], float(score[i]), max(0.0, float(left[i])), max(0.0, float(top[i])),
                min(1.0, float(left[i] + w[i])), min(1.0, float(top[i] + h[i])))
        if all(b.kind != o.kind or overlap(b, o) < SAME for o in result):
            result.append(b)
    return result


def overlap(a: Box, b: Box) -> float:
    """Common area / area of both together: 1 = the same box, 0 = apart."""
    common = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0)) * max(0.0, min(a.y1, b.y1) - max(a.y0, b.y0))
    both = (a.x1 - a.x0) * (a.y1 - a.y0) + (b.x1 - b.x0) * (b.y1 - b.y0) - common
    return common / both if both > 0 else 0.0


class HudReader:
    """Runs the exported model with OpenCV, the way the app would."""

    def __init__(self, path: Path) -> None:
        self.net = cv2.dnn.readNet(str(path))

    def __call__(self, frame: np.ndarray, threshold: float = THRESHOLD) -> list[Box]:
        self.net.setInput(to_input(frame))
        return decode(self.net.forward(), threshold)


# ------------------------------------------------------------------ scoring
@dataclass
class Count:
    right: int = 0
    wrong: int = 0  # reported, but not there
    missed: int = 0

    @property
    def precision(self) -> float | None:
        """Share of what it reported that is really there."""
        n = self.right + self.wrong
        return self.right / n if n else None

    @property
    def recall(self) -> float | None:
        """Share of what is there that it found."""
        n = self.right + self.missed
        return self.right / n if n else None


def compare(found: list[Box], truth: list[Box], counts: dict[str, Count]) -> None:
    """Add one picture to ``counts``. Every true box can be found once."""
    left = list(truth)
    for f in sorted(found, key=lambda b: -b.score):
        same = [t for t in left if t.kind == f.kind and overlap(f, t) >= SAME]
        count = counts.setdefault(f.kind, Count())
        if same:
            left.remove(max(same, key=lambda t: overlap(f, t)))
            count.right += 1
        else:
            count.wrong += 1
    for t in left:
        counts.setdefault(t.kind, Count()).missed += 1
