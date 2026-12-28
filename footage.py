"""Footage recordings: what the AI saw on each planner call, what it was told, and what it decided.

A recording lives in %LOCALAPPDATA%\\Leonida\\footage\\<YYYYmmdd-HHMMSS>\\ :

    meta.json        provider, model, effort, system rules, objective, minimap/compass boxes
    samples.jsonl    one line per planner call (objective, telemetry, history, guide ref, decision, cost)
    frames/000001.jpg  the exact JPEG the model received
    guides/<hash>.txt  guide excerpts, stored once each
    labels.json      the correct answers you mark in the Lab (optional)
    runs/*.jsonl     replays of this recording against other models (see lab.py)

Everything the model saw is kept, so a replay asks another model exactly the same question.
Recordings contain only game frames and prompt text: no API keys, nothing from your PC.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import shutil
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from paths import DATA_DIR

log = logging.getLogger(__name__)

FOOTAGE_DIR = DATA_DIR / "footage"


# ------------------------------------------------------------------ recorder
class FootageRecorder:
    """Writes a recording while the agent runs. ``record`` is called from the planner worker."""

    def __init__(self, meta: dict, root: Path | None = None) -> None:
        root = root or FOOTAGE_DIR
        self.folder = root / time.strftime("%Y%m%d-%H%M%S")
        n = 1
        while self.folder.exists():  # two sessions in the same second
            n += 1
            self.folder = root / (time.strftime("%Y%m%d-%H%M%S") + f"-{n}")
        (self.folder / "frames").mkdir(parents=True)
        (self.folder / "guides").mkdir()
        self.meta = {"created": time.strftime("%Y-%m-%d %H:%M:%S"), **meta}
        self._write_json("meta.json", self.meta)
        self._lock = threading.Lock()
        self._n = 0
        self._guides: set[str] = set()
        self.bytes_written = 0

    def _write_json(self, name: str, data) -> None:
        (self.folder / name).write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def record(self, jpeg: bytes, objective: str, guide_excerpt: str, telemetry: str, history: list[str],
               result, target: str = "") -> int:
        """Save one planner call. ``result`` is a BrainResult. Returns the sample id."""
        with self._lock:
            self._n += 1
            sid = self._n
            guide_ref = ""
            if guide_excerpt:
                guide_ref = hashlib.sha1(guide_excerpt.encode("utf-8")).hexdigest()[:16]
                if guide_ref not in self._guides:
                    (self.folder / "guides" / f"{guide_ref}.txt").write_text(guide_excerpt, encoding="utf-8")
                    self._guides.add(guide_ref)
            frame = f"{sid:06d}.jpg"
            (self.folder / "frames" / frame).write_bytes(jpeg)
            d = result.decision
            line = {"id": sid, "t": time.time(), "frame": frame, "objective": objective, "target": target,
                    "telemetry": telemetry, "history": list(history), "guide": guide_ref,
                    "decision": d.model_dump() if d is not None else None, "error": result.error,
                    "served_by": result.served_by, "in_tokens": result.in_tokens,
                    "out_tokens": result.out_tokens, "cost": result.call_cost_usd, "latency": result.latency_s}
            text = json.dumps(line, ensure_ascii=False) + "\n"
            with open(self.folder / "samples.jsonl", "a", encoding="utf-8") as f:
                f.write(text)
            self.bytes_written += len(jpeg) + len(text)
            return sid

    @property
    def count(self) -> int:
        return self._n


# ----------------------------------------------------------------- recording
@dataclass
class Sample:
    id: int
    frame: str
    objective: str
    telemetry: str
    history: list[str]
    guide: str
    decision: dict | None
    error: str | None = None
    target: str = ""
    served_by: str = ""
    in_tokens: int = 0
    out_tokens: int = 0
    cost: float = 0.0
    latency: float = 0.0
    t: float = 0.0


@dataclass
class Label:
    """The correct answer for one frame. ``None`` = not labelled (not scored); an empty list = labelled
    'none visible'."""
    actions: list[str] | None = None  # acceptable actions
    target_status: str | None = None
    pickups: list[str] | None = None
    trophies: list[str] | None = None
    note: str = ""
    hazards: list[str] | None = None

    @property
    def empty(self) -> bool:
        return (self.actions is None and self.target_status is None and self.pickups is None
                and self.trophies is None and self.hazards is None and not self.note)


@dataclass
class Recording:
    folder: Path
    meta: dict
    samples: list[Sample] = field(default_factory=list)
    labels: dict[int, Label] = field(default_factory=dict)

    @classmethod
    def load(cls, folder: Path) -> Recording:
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        rec = cls(folder, meta)
        path = folder / "samples.jsonl"
        if path.exists():
            names = Sample.__dataclass_fields__.keys()
            for raw in path.read_text(encoding="utf-8").splitlines():
                if not raw.strip():
                    continue
                try:
                    d = json.loads(raw)
                except ValueError:
                    continue  # a line cut off by a crash
                rec.samples.append(Sample(**{k: v for k, v in d.items() if k in names}))
        lp = folder / "labels.json"
        if lp.exists():
            bad = None
            try:
                saved = dict(json.loads(lp.read_text(encoding="utf-8")))
            except (ValueError, TypeError) as exc:
                saved, bad = {}, exc
            for k, v in saved.items():
                try:
                    rec.labels[int(k)] = Label(**v)
                except (ValueError, TypeError) as exc:
                    bad = exc
            if bad is not None:  # the next label writes the file anew: keep what is in it
                log.warning("Some labels of %s could not be read (%s); a copy is kept", folder.name, bad)
                shutil.copyfile(lp, folder / "labels.damaged.json")
        return rec

    @property
    def name(self) -> str:
        return self.folder.name

    def frame_bytes(self, s: Sample) -> bytes:
        return (self.folder / "frames" / s.frame).read_bytes()

    def guide_text(self, s: Sample) -> str:
        if not s.guide:
            return ""
        p = self.folder / "guides" / f"{s.guide}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else ""

    def sample(self, sid: int) -> Sample | None:
        return next((s for s in self.samples if s.id == sid), None)

    def set_label(self, sid: int, label: Label) -> None:
        if label.empty:
            self.labels.pop(sid, None)
        else:
            self.labels[sid] = label
        data = {str(k): asdict(v) for k, v in sorted(self.labels.items())}
        (self.folder / "labels.json").write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def summary(self) -> str:
        m = self.meta
        return (f"{self.name} · {len(self.samples)} frames · {len(self.labels)} labelled · "
                f"{m.get('provider', '?')}/{m.get('model', '?')} · {m.get('objective', '')[:60]}")


def list_recordings(root: Path | None = None) -> list[Path]:
    root = root or FOOTAGE_DIR
    if not root.exists():
        return []
    return sorted((p for p in root.iterdir() if (p / "meta.json").exists()), reverse=True)


def split_list(text: str) -> list[str]:
    """'Letter Scrap #7, Paper Trail' -> ['Letter Scrap #7', 'Paper Trail'] (commas or semicolons)."""
    return [x.strip() for x in re.split(r"[,;\n]", text) if x.strip()]
