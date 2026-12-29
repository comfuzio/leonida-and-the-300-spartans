"""Trains the HUD model and writes it as an ONNX file. Needs PyTorch: see README.md in this folder.

    python tools/model/train.py --out models/hud --minutes 60
    python tools/model/train.py --out models/hud --start models/hud.pt --minutes 60 --recording <folder> <folder>

Writes <out>.pt (to go on training from), <out>.onnx (what the app would load) and <out>.json (how it was made).
Without recordings it learns from drawn pictures only. With --recording a share of every step comes from the
labelled pictures of those recordings. Keep at least one recording out: check.py needs pictures the model has
never seen, and pictures of the same session look too much alike to prove anything.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import generate  # noqa: E402
import hud  # noqa: E402


# -------------------------------------------------------------------- model
def _conv(i: int, o: int, size: int = 3, step: int = 1, groups: int = 1) -> list[nn.Module]:
    return [nn.Conv2d(i, o, size, step, size // 2, groups=groups, bias=False), nn.BatchNorm2d(o)]


class Look(nn.Module):
    """Looks at the neighbourhood in every channel, then mixes the channels, and adds that to what was there."""

    def __init__(self, n: int, size: int = 3) -> None:
        super().__init__()
        self.path = nn.Sequential(*_conv(n, n, size, groups=n), nn.ReLU(), *_conv(n, n, 1))

    def forward(self, x):
        return torch.relu(x + self.path(x))


class HudNet(nn.Module):
    """Written for Leonida from plain building blocks. The picture shrinks to 1/8, where small symbols are still
    apart; a copy shrinks on to 1/32 and comes back, so that every cell also knows what is around it."""

    def __init__(self) -> None:
        super().__init__()
        self.fine = nn.Sequential(*_conv(3, 16, step=2), nn.ReLU(), *_conv(16, 32, step=2), nn.ReLU(), Look(32),
                                  *_conv(32, 64, step=2), nn.ReLU(), Look(64), Look(64), Look(64))
        self.mid = nn.Sequential(*_conv(64, 96, step=2), nn.ReLU(), Look(96, 5), Look(96, 5))
        self.wide = nn.Sequential(*_conv(96, 128, step=2), nn.ReLU(), Look(128, 5), Look(128, 5))
        self.wide_to_mid = nn.Sequential(*_conv(128, 96, 1))
        self.mid_to_fine = nn.Sequential(*_conv(96, 64, 1))
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.join_mid, self.join_fine = Look(96), Look(64)
        self.scores, self.boxes = nn.Conv2d(64, hud.N, 1), nn.Conv2d(64, 8, 1)
        nn.init.constant_(self.scores.bias, -4.6)  # at first: "nothing here" (1 %), as in nearly every cell

    def forward(self, x):
        """Scores before the sigmoid and box numbers, in one block."""
        fine = self.fine(x)
        mid = self.mid(fine)
        mid = self.join_mid(mid + self.up(self.wide_to_mid(self.wide(mid))))
        fine = self.join_fine(fine + self.up(self.mid_to_fine(mid)))
        return torch.cat([self.scores(fine), self.boxes(fine)], 1)


class Finished(nn.Module):
    """What is exported: scores from 0 to 1, ready for hud.decode."""

    def __init__(self, net: HudNet) -> None:
        super().__init__()
        self.net = net

    def forward(self, x):
        out = self.net(x)
        return torch.cat([torch.sigmoid(out[:, :hud.N]), out[:, hud.N:]], 1)


def loss(out, answer, care, near):
    """Scores: cells that are already right count little, because nearly all cells are empty. Boxes: plain distance."""
    found = max(1.0, float(answer[:, :hud.N].sum()))
    raw, want = out[:, :hud.N], answer[:, :hud.N]
    off = (torch.sigmoid(raw) - want).abs() ** 2
    each = nn.functional.binary_cross_entropy_with_logits(raw, want, reduction="none")
    score = (each * off * care).sum() / found
    size = 0.0
    for i in range(2):
        part = slice(hud.N + 4 * i, hud.N + 4 * i + 4)
        mask = near[:, i:i + 1]
        size = size + (nn.functional.smooth_l1_loss(out[:, part], answer[:, part], reduction="none", beta=0.2)
                       * mask).sum() / mask.sum().clamp(min=1) / 4
    return score + 2 * size


# ----------------------------------------------------------------- pictures
class Pictures(threading.Thread):
    """Draws ahead while the model learns."""

    def __init__(self, recordings: list[Path], share: float, batch: int, first: int) -> None:
        super().__init__(daemon=True)
        self.real = [(folder, sid, boxes) for folder in recordings for sid, boxes in hud.load_labels(folder).items()]
        self.share, self.batch, self.seed = share if self.real else 0.0, batch, first
        self.rng = np.random.default_rng(first)
        self.ready: queue.Queue = queue.Queue(4)
        self.over = threading.Event()

    def _one(self):
        if self.rng.random() < self.share:
            folder, sid, boxes = self.real[self.rng.integers(len(self.real))]
            return generate.wear(self.rng, hud.read_frame(folder, sid)), boxes
        self.seed += 1
        return generate.picture(self.seed)

    def _batch(self):
        items = [self._one() for _ in range(self.batch)]
        parts = zip(*(hud.encode(boxes) for _, boxes in items))
        return [torch.from_numpy(np.concatenate([hud.to_input(frame) for frame, _ in items])),
                *(torch.from_numpy(np.stack(p)) for p in parts)]

    def run(self) -> None:
        while not self.over.is_set():
            try:
                made = self._batch()
            except Exception as exc:  # hand it to the training loop, which would wait for ever otherwise
                self.ready.put(exc)
                return
            while not self.over.is_set():
                try:
                    self.ready.put(made, timeout=0.5)
                    break
                except queue.Full:
                    continue  # the model is slower than the drawing: look whether it is over, then wait on

    def take(self):
        made = self.ready.get()
        if isinstance(made, Exception):
            raise made
        return made


# ------------------------------------------------------------------- export
def export(net: HudNet, path: Path) -> float:
    """Write the ONNX file and compare it, run by OpenCV, with the original. -> largest difference"""
    net.eval()
    whole = Finished(net).eval()
    sample = hud.to_input(generate.picture(generate.CHECK_SEED - 1)[0])
    torch.onnx.export(whole, (torch.from_numpy(sample),), str(path), input_names=["picture"], output_names=["answer"],
                      opset_version=18, dynamo=True, external_data=False)
    with torch.no_grad():
        want = whole(torch.from_numpy(sample)).numpy()
    reader = cv2.dnn.readNet(str(path))
    reader.setInput(sample)
    off = float(np.abs(reader.forward() - want).max())
    if off > 0.01:
        raise SystemExit(f"OpenCV reads {path} differently from PyTorch (by {off:.3f}): do not use it")
    return off


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the HUD model")
    ap.add_argument("--out", type=Path, required=True, help="where to write, without an ending")
    ap.add_argument("--minutes", type=float, default=60)
    ap.add_argument("--start", type=Path, help="a .pt file to go on from")
    ap.add_argument("--recording", type=Path, nargs="*", default=[], help="labelled recordings to learn from")
    ap.add_argument("--share", type=float, default=0.5, help="share of real pictures, if there are any")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--rate", type=float, default=4e-3)
    ap.add_argument("--threads", type=int, default=4, help="for everything together")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, a.threads - 1))  # one is for the drawing
    cv2.setNumThreads(1)
    torch.manual_seed(1)
    net, seen, before = HudNet(), 0, {}
    if a.start:
        saved = torch.load(a.start, weights_only=True)  # numbers only: such a file cannot run code
        if saved["kinds"] != list(hud.KINDS):
            raise SystemExit(f"{a.start} was trained for other kinds of elements")
        net.load_state_dict(saved["net"])
        seen, before = saved["seen"], saved["made"]
    names = sorted({*before.get("recordings", []), *(r.resolve().name for r in a.recording)})
    pictures = Pictures(a.recording, a.share, a.batch, seen)
    if a.recording and not pictures.real:
        raise SystemExit("These recordings have no hud.json yet: mark them with label.py first")
    print(f"{sum(p.numel() for p in net.parameters()):,} numbers to learn, {len(pictures.real)} real pictures", flush=True)
    pictures.start()
    best = torch.optim.AdamW(net.parameters(), lr=a.rate, weight_decay=1e-3)
    net.train()
    begin = said = time.monotonic()
    step, total, losses = 0, a.minutes * 60, []
    while (gone := time.monotonic() - begin) < total:
        x, answer, care, near = pictures.take()
        warm = min(1.0, (step + 1) / 30)
        for group in best.param_groups:  # slowly in, then smaller and smaller steps until the time is over
            group["lr"] = a.rate * warm * (0.02 + 0.98 * (1 + math.cos(math.pi * gone / total)) / 2)
        wrong = loss(net(x), answer, care, near)
        best.zero_grad()
        wrong.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        best.step()
        step += 1
        losses.append(float(wrong.detach()))
        if time.monotonic() - said > 15:
            said = time.monotonic()
            print(f"{gone:5.0f} s  step {step}  loss {np.mean(losses[-30:]):.3f}", flush=True)
    pictures.over.set()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    made = {"kinds": list(hud.KINDS), "input": [hud.INPUT_W, hud.INPUT_H], "recordings": names,
            "drawn_pictures": pictures.seed, "steps": before.get("steps", 0) + step,
            "minutes": round(before.get("minutes", 0) + (time.monotonic() - begin) / 60, 1),
            "loss": round(float(np.mean(losses[-30:])), 4), "torch": str(torch.__version__)}
    torch.save({"net": net.state_dict(), "kinds": list(hud.KINDS), "seen": pictures.seed, "made": made},
               a.out.with_suffix(".pt"))
    off = export(net, a.out.with_suffix(".onnx"))
    a.out.with_suffix(".json").write_text(json.dumps(made, indent=1), encoding="utf-8")
    print(f"{step} steps, {step * a.batch} pictures. {a.out.with_suffix('.onnx')}: "
          f"{a.out.with_suffix('.onnx').stat().st_size / 1e6:.2f} MB, OpenCV and PyTorch differ by {off:.1e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
