"""Checks an exported HUD model on pictures it has never seen, run by OpenCV as the app would run it.

    python tools/model/check.py models/hud.onnx                        # 200 drawn pictures
    python tools/model/check.py models/hud.onnx --recording <folder>   # the labelled pictures of real recordings

Drawn pictures only prove that the chain works. How good the model is in the game, only recordings can tell.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Iterable
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402
import hud  # noqa: E402


def drawn(count: int, first: int = generate.CHECK_SEED):
    return (generate.picture(first + i) for i in range(count))


def recorded(folders: list[Path]):
    for folder in folders:
        for sid, boxes in hud.load_labels(folder).items():
            yield hud.read_frame(folder, sid), boxes


def check(reader, pictures: Iterable, threshold: float = hud.THRESHOLD) -> tuple[dict[str, hud.Count], list[float], int]:
    """-> (counts per kind, ms per picture, how many pictures had nothing on them but something was reported)"""
    counts: dict[str, hud.Count] = {}
    times, ghosts = [], 0
    for frame, truth in pictures:
        t = time.perf_counter()
        found = reader(frame, threshold)
        times.append((time.perf_counter() - t) * 1000)
        hud.compare(found, truth, counts)
        ghosts += bool(found and not truth)
    return counts, times, ghosts


def table(counts: dict[str, hud.Count]) -> str:
    def share(v: float | None) -> str:
        return "-" if v is None else f"{100 * v:.0f}%"

    whole = hud.Count(*(sum(getattr(c, f) for c in counts.values()) for f in ("right", "wrong", "missed")))
    lines = [f"{'kind':<9}{'there':>7}{'found':>7}{'wrong':>7}{'precision':>11}{'recall':>8}"]
    for name, c in [(k, counts[k]) for k in hud.KINDS if k in counts] + [("all", whole)]:
        lines.append(f"{name:<9}{c.right + c.missed:>7}{c.right:>7}{c.wrong:>7}{share(c.precision):>11}{share(c.recall):>8}")
    return "\n".join(lines)


def known(model: Path, folders: list[Path]) -> list[str]:
    """Recordings the model has learnt from: checking on these proves nothing."""
    made = model.with_suffix(".json")
    if not made.exists():
        return []
    used = json.loads(made.read_text(encoding="utf-8")).get("recordings", [])
    return [f.resolve().name for f in folders if f.resolve().name in used]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Check a HUD model on unseen pictures")
    ap.add_argument("model", type=Path)
    ap.add_argument("--recording", type=Path, nargs="*", default=[])
    ap.add_argument("--count", type=int, default=200, help="drawn pictures, if no recording is given")
    ap.add_argument("--threshold", type=float, default=hud.THRESHOLD)
    ap.add_argument("--threads", type=int, default=4, help="the app uses 4 at most")
    a = ap.parse_args(argv)
    used = known(a.model, a.recording)
    if used:
        print("The model was trained with " + ", ".join(used) + ": choose recordings it has not seen")
        return 1
    cv2.setNumThreads(a.threads)
    reader = hud.HudReader(a.model)
    pictures = recorded(a.recording) if a.recording else drawn(a.count)
    counts, times, ghosts = check(reader, pictures, a.threshold)
    if not times:
        print("No labelled pictures there: mark some with label.py first")
        return 1
    print(f"{len(times)} " + ("real pictures" if a.recording else "DRAWN pictures (not the game)"))
    print(table(counts))
    print(f"something reported on a picture with nothing on it: {ghosts}")
    later = times[1:] or times  # the first one also sets the model up
    print(f"{np.median(later):.1f} ms per picture (middle), {np.percentile(later, 95):.1f} ms (19 of 20 are faster), "
          f"{a.threads} threads; file {a.model.stat().st_size / 1e6:.2f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
