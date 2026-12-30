"""Footage lab: replay a recording against any AI provider/model, score it against your labels,
and compare models side by side - without the console.

GUI: the Lab tab. Command line (uses the keys saved in the app):

    .venv\\Scripts\\python lab.py list
    .venv\\Scripts\\python lab.py estimate <recording> --provider openai --model gpt-6-luna
    .venv\\Scripts\\python lab.py run <recording> --provider gemini --model gemini-3.5-flash-lite --limit 30
    .venv\\Scripts\\python lab.py report <recording>

<recording> is a folder name from ``list`` (or "latest"). Each replay asks the model exactly what
the original model was asked for that frame: same image, objective, telemetry, notes and guide.
"""

from __future__ import annotations

import argparse
import html
import json
import logging
import re
import sys
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from ai_providers import PROVIDERS, estimate
from footage import FOOTAGE_DIR, Recording, list_recordings
from progress import normalize

log = logging.getLogger(__name__)

RECORDED = "recorded"


# ---------------------------------------------------------------------- runs
@dataclass
class Run:
    name: str
    provider: str
    model: str
    effort: str = ""
    created: str = ""
    results: dict[int, dict] = field(default_factory=dict)  # sample id -> {decision, error, cost, latency}
    currency: str = "$"

    @property
    def label(self) -> str:
        return f"{self.provider} / {self.model}" + (f" ({self.effort})" if self.effort else "")


def recorded_run(rec: Recording) -> Run:
    """The original session as a run, so it is compared like any replay."""
    m = rec.meta
    run = Run(RECORDED, m.get("provider", "?"), m.get("model", "?"), m.get("effort", ""), m.get("created", ""),
              currency=PROVIDERS.get(m.get("provider", ""), PROVIDERS["claude"]).currency)
    for s in rec.samples:
        run.results[s.id] = {"decision": s.decision, "error": s.error, "cost": s.cost, "latency": s.latency}
    return run


def load_runs(rec: Recording) -> list[Run]:
    runs = [recorded_run(rec)]
    folder = rec.folder / "runs"
    for p in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        lines = p.read_text(encoding="utf-8").splitlines()
        if not lines:
            continue
        try:
            head = json.loads(lines[0])["run"]
        except (ValueError, KeyError) as exc:
            log.warning("Lab: the run %s cannot be read and is left out: %r", p.name, exc)
            continue
        run = Run(p.stem, head["provider"], head["model"], head.get("effort", ""), head.get("created", ""),
                  currency=head.get("currency", "$"))
        for raw in lines[1:]:
            try:
                d = json.loads(raw)
                run.results[int(d["id"])] = d
            except (ValueError, KeyError):
                continue  # a line cut off by a crash
        runs.append(run)
    return runs


def estimate_replay(rec: Recording, provider: str, model: str, ids: list[int] | None = None) -> float | None:
    """Rough cost of a replay, from the token counts of the original calls. Image tokens differ between
    providers, so treat it as an order of magnitude. None if the model's price is unknown."""
    info = PROVIDERS.get(provider)
    if info is None or info.model(model) is None:
        return None
    chosen = [s for s in rec.samples if ids is None or s.id in ids]
    return sum(estimate(provider, model, s.in_tokens or 2500, s.out_tokens or 300) for s in chosen)


def replay(rec: Recording, brain, provider: str, ids: list[int] | None = None, workers: int = 3,
           progress: Callable[[int, int, str], None] = lambda i, n, s: None,
           stop: threading.Event | None = None) -> Run:
    """Ask ``brain`` (any ai_providers brain) about each sample. Results are written as they arrive,
    so a stopped or crashed replay keeps what it already paid for."""
    samples = [s for s in rec.samples if ids is None or s.id in ids]
    created = time.strftime("%Y-%m-%d %H:%M:%S")
    safe = re.sub(r"[^A-Za-z0-9._-]+", "-", f"{provider}__{brain.model}")
    name = f"{time.strftime('%Y%m%d-%H%M%S')}__{safe}"
    run = Run(name, provider, brain.model, getattr(brain, "effort", ""), created,
              currency=getattr(brain, "currency", "$"))
    (rec.folder / "runs").mkdir(exist_ok=True)
    path = rec.folder / "runs" / f"{name}.jsonl"
    lock = threading.Lock()
    with open(path, "w", encoding="utf-8") as f:
        f.write(json.dumps({"run": {"provider": provider, "model": brain.model, "effort": run.effort,
                                    "created": created, "currency": run.currency}}) + "\n")

    def one(s):
        if stop is not None and stop.is_set():
            return s, None
        return s, brain.decide(rec.frame_bytes(s), s.objective, rec.guide_text(s), s.telemetry, s.history)

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = [pool.submit(one, s) for s in samples]
        for fut in as_completed(futures):
            s, res = fut.result()
            done += 1
            if res is None:
                continue
            d = res.decision
            entry = {"id": s.id, "decision": d.model_dump() if d is not None else None, "error": res.error,
                     "cost": res.call_cost_usd, "latency": res.latency_s, "in": res.in_tokens, "out": res.out_tokens}
            with lock:
                run.results[s.id] = entry
                with open(path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            progress(done, len(samples), f"#{s.id}: " + (d.action if d is not None else f"error {res.error}"))
    return run


# ------------------------------------------------------------------- scoring
@dataclass
class Score:
    run: Run
    frames: int = 0
    valid: int = 0
    action_n: int = 0
    action_ok: int = 0
    status_n: int = 0
    status_ok: int = 0
    pick_tp: int = 0
    pick_fp: int = 0
    pick_fn: int = 0
    troph_tp: int = 0
    troph_fp: int = 0
    troph_fn: int = 0
    hazard_tp: int = 0
    hazard_fp: int = 0
    hazard_fn: int = 0
    hazard_n: int = 0
    hazard_exact: int = 0
    agree_n: int = 0
    agree: int = 0
    cost: float = 0.0
    latency: float = 0.0

    @staticmethod
    def _pct(a: int, b: int) -> str:
        return f"{100 * a / b:.0f}%" if b else "-"

    def precision(self, kind: str) -> str:
        values = {"pickups": (self.pick_tp, self.pick_fp), "trophies": (self.troph_tp, self.troph_fp),
                  "hazards": (self.hazard_tp, self.hazard_fp)}
        tp, fp = values[kind]
        return self._pct(tp, tp + fp)

    def recall(self, kind: str) -> str:
        values = {"pickups": (self.pick_tp, self.pick_fn), "trophies": (self.troph_tp, self.troph_fn),
                  "hazards": (self.hazard_tp, self.hazard_fn)}
        tp, fn = values[kind]
        return self._pct(tp, tp + fn)

    def row(self) -> dict[str, str]:
        n = max(1, self.valid)
        return {"Run": self.run.label + (" · original" if self.run.name == RECORDED else ""),
                "Frames": str(self.frames), "Valid": self._pct(self.valid, self.frames),
                "Action ok": self._pct(self.action_ok, self.action_n),
                "Status ok": self._pct(self.status_ok, self.status_n),
                "Pickups P/R": f"{self.precision('pickups')} / {self.recall('pickups')}",
                "Trophies P/R": f"{self.precision('trophies')} / {self.recall('trophies')}",
                "Hazard frames": str(self.hazard_n),
                "Hazards P/R": f"{self.precision('hazards')} / {self.recall('hazards')}",
                "Hazards exact": self._pct(self.hazard_exact, self.hazard_n),
                "Same as original": self._pct(self.agree, self.agree_n),
                "Avg latency": f"{self.latency / n:.1f}s",
                "Cost / frame": f"{self.run.currency}{self.cost / max(1, self.frames):.4f}",
                "Total": f"{self.run.currency}{self.cost:.3f}"}


def _names(items) -> set[str]:
    return {normalize(x) for x in items or [] if normalize(x)}


def score(rec: Recording, run: Run, original: Run | None = None) -> Score:
    sc = Score(run)
    for sid, r in run.results.items():
        sc.frames += 1
        sc.cost += r.get("cost") or 0.0
        sc.latency += r.get("latency") or 0.0
        d = r.get("decision")
        if d is None:
            continue
        sc.valid += 1
        lab = rec.labels.get(sid)
        if lab is not None:
            if lab.actions:
                sc.action_n += 1
                sc.action_ok += d.get("action") in lab.actions
            if lab.target_status:
                sc.status_n += 1
                sc.status_ok += d.get("target_status") == lab.target_status
            for kind, truth in (("pickups", lab.pickups), ("trophies", lab.trophies)):
                if truth is None:
                    continue
                want, got = _names(truth), _names(d.get(f"{kind}_seen"))
                tp, fp, fn = len(want & got), len(got - want), len(want - got)
                if kind == "pickups":
                    sc.pick_tp, sc.pick_fp, sc.pick_fn = sc.pick_tp + tp, sc.pick_fp + fp, sc.pick_fn + fn
                else:
                    sc.troph_tp, sc.troph_fp, sc.troph_fn = sc.troph_tp + tp, sc.troph_fp + fp, sc.troph_fn + fn
            if lab.hazards is not None and isinstance(d.get("hazards_seen"), list):
                want, got = _names(lab.hazards), _names(d.get("hazards_seen"))
                sc.hazard_n += 1
                sc.hazard_exact += int(want == got)
                sc.hazard_tp += len(want & got)
                sc.hazard_fp += len(got - want)
                sc.hazard_fn += len(want - got)
        if original is not None and run is not original:
            od = (original.results.get(sid) or {}).get("decision")
            if od is not None:
                sc.agree_n += 1
                sc.agree += od.get("action") == d.get("action") and od.get("target_status") == d.get("target_status")
    return sc


# -------------------------------------------------------------------- report
def write_report(rec: Recording, runs: list[Run] | None = None) -> Path:
    runs = runs or load_runs(rec)
    original = next((r for r in runs if r.name == RECORDED), None)
    scores = [score(rec, r, original) for r in runs]
    cols = list(scores[0].row().keys()) if scores else []
    summary = "<tr>" + "".join(f"<th>{html.escape(c)}</th>" for c in cols) + "</tr>" + "".join(
        "<tr>" + "".join(f"<td>{html.escape(v)}</td>" for v in sc.row().values()) + "</tr>" for sc in scores)

    def cell(r: Run, sid: int) -> str:
        res = r.results.get(sid)
        if res is None:
            return "<td class='na'>-</td>"
        d = res.get("decision")
        if d is None:
            return f"<td class='bad'>error<div class='d'>{html.escape(str(res.get('error'))[:80])}</div></td>"
        lab = rec.labels.get(sid)
        ok = None
        if lab is not None:
            checks = []
            if lab.actions:
                checks.append(d.get("action") in lab.actions)
            if lab.target_status:
                checks.append(d.get("target_status") == lab.target_status)
            for kind, truth in (("pickups", lab.pickups), ("trophies", lab.trophies)):
                if truth is not None:
                    checks.append(_names(truth) == _names(d.get(f"{kind}_seen")))
            if lab.hazards is not None and isinstance(d.get("hazards_seen"), list):
                checks.append(_names(lab.hazards) == _names(d.get("hazards_seen")))
            ok = all(checks) if checks else None
        cls = "" if ok is None else ("good" if ok else "bad")
        seen = ", ".join((d.get("pickups_seen") or []) + [f"🏆 {t}" for t in d.get("trophies_seen") or []]
                          + [f"⚠ {h}" for h in d.get("hazards_seen") or []])
        status = d.get("target_status", "")
        return (f"<td class='{cls}'><b>{html.escape(d.get('action', ''))}</b>"
                + (f" · {html.escape(status)}" if status and status != "working" else "")
                + (f"<div class='d'>{html.escape(seen)}</div>" if seen else "")
                + f"<div class='d'>{html.escape(d.get('observation', '')[:140])}</div></td>")

    def label_cell(sid: int) -> str:
        lab = rec.labels.get(sid)
        if lab is None:
            return "<td class='na'>not labelled</td>"
        parts = []
        if lab.actions:
            parts.append("action: " + " / ".join(lab.actions))
        if lab.target_status:
            parts.append("status: " + lab.target_status)
        if lab.pickups is not None:
            parts.append("pickups: " + (", ".join(lab.pickups) or "none"))
        if lab.trophies is not None:
            parts.append("trophies: " + (", ".join(lab.trophies) or "none"))
        if lab.hazards is not None:
            parts.append("hazards: " + (", ".join(lab.hazards) or "none"))
        if lab.note:
            parts.append(lab.note)
        return "<td class='lab'>" + "<br>".join(html.escape(p) for p in parts) + "</td>"

    head = "<tr><th>Frame</th><th>Correct answer</th>" + "".join(
        f"<th>{html.escape(r.label)}</th>" for r in runs) + "</tr>"
    rows = "".join(
        f"<tr><td><a href='frames/{s.frame}'><img src='frames/{s.frame}'></a><div class='d'>#{s.id} "
        f"{html.escape(s.target or s.objective[:50])}</div></td>{label_cell(s.id)}"
        + "".join(cell(r, s.id) for r in runs) + "</tr>" for s in rec.samples)
    page = _PAGE.format(title=html.escape(rec.name), meta=html.escape(rec.summary()), summary=summary, head=head,
                        rows=rows)
    path = rec.folder / "lab_report.html"
    path.write_text(page, encoding="utf-8")
    return path


_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Leonida lab · {title}</title>
<style>
body{{background:#0b0d12;color:#e7e9ee;font:14px/1.45 "Segoe UI",system-ui,sans-serif;margin:0;padding:28px}}
h1{{margin:0;font-size:22px}}h2{{font-size:15px;color:#8a91a3;text-transform:uppercase;letter-spacing:1px;margin-top:28px}}
.meta,.d{{color:#8a91a3}}.d{{font-size:12px}}a{{color:#2dd4bf}}
table{{border-collapse:collapse;margin-top:8px}}td,th{{padding:7px 9px;border-bottom:1px solid #252b37;text-align:left;vertical-align:top}}
th{{color:#8a91a3;font-weight:600;position:sticky;top:0;background:#0b0d12}}img{{width:220px;border-radius:6px}}
td.good{{background:rgba(34,197,94,.12)}}td.bad{{background:rgba(239,68,68,.14)}}td.na{{color:#858da0}}td.lab{{color:#f59e0b}}
</style></head><body><h1>Footage lab · {title}</h1><div class="meta">{meta}</div>
<h2>Scores</h2><table>{summary}</table>
<p class="d">Action/Status/Pickups/Trophies/Hazards are scored only on labelled frames. Hazard frames counts
labelled frames with a hazard output; Hazards exact is the fraction with an exactly matching category set.
P/R = category-level precision / recall.
Hazards are category-level labels for visible hazards that block, cross, or make the immediate planned path uncertain;
older decisions without hazards_seen are skipped for hazard scoring.
"Same as original" = same action and target status as the recorded model.</p>
<h2>Frames</h2><table>{head}{rows}</table></body></html>
"""


# ----------------------------------------------------------------------- CLI
def _find(name: str) -> Recording:
    recs = list_recordings()
    if not recs:
        sys.exit(f"No recordings in {FOOTAGE_DIR} yet - tick 'Record footage' in the app and run a session.")
    path = recs[0] if name == "latest" else next((p for p in recs if p.name == name), None)
    if path is None:
        p = Path(name)
        path = p if (p / "meta.json").exists() else None
    if path is None:
        sys.exit(f"Recording {name!r} not found. Try: python lab.py list")
    return Recording.load(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="lab.py", description="Leonida footage lab")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list recordings")
    for name in ("estimate", "run"):
        p = sub.add_parser(name, help="estimate the cost of / run a replay")
        p.add_argument("recording")
        p.add_argument("--provider", default="claude", choices=sorted(PROVIDERS))
        p.add_argument("--model", required=True)
        p.add_argument("--effort", default="low")
        p.add_argument("--limit", type=int, default=0, help="only the first N frames")
        p.add_argument("--labelled", action="store_true", help="only labelled frames")
        p.add_argument("--base-url", default=None, help="for --provider custom")
        p.add_argument("--workers", type=int, default=3)
        p.add_argument("--yes", action="store_true", help="do not ask before spending")
    p = sub.add_parser("report", help="write the comparison report")
    p.add_argument("recording")
    a = ap.parse_args(argv)

    if a.cmd == "list":
        for path in list_recordings():
            print(Recording.load(path).summary())
        return 0
    rec = _find(a.recording)
    if a.cmd == "report":
        print(write_report(rec))
        return 0
    ids = [s.id for s in rec.samples if (not a.labelled or s.id in rec.labels)]
    if a.limit:
        ids = ids[:a.limit]
    est = estimate_replay(rec, a.provider, a.model, ids)
    cur = PROVIDERS[a.provider].currency
    print(f"{len(ids)} frames · estimated cost: " + (f"~{cur}{est:.3f}" if est is not None else "unknown (model "
                                                    "not in the price list)"))
    if a.cmd == "estimate":
        return 0
    if not a.yes and input("Run it? [y/N] ").strip().lower() != "y":
        return 1
    import secrets_store
    from ai_providers import make_brain
    brain = make_brain(a.provider, a.model, a.effort, secrets_store.resolve_key(a.provider),
                       rec.meta.get("rules"), a.base_url)
    run = replay(rec, brain, a.provider, ids, a.workers,
                 progress=lambda i, n, s: print(f"[{i}/{n}] {s}", flush=True))
    sc = score(rec, run, recorded_run(rec))
    for k, v in sc.row().items():
        print(f"{k:>16}: {v}")
    print(write_report(rec))
    return 0


if __name__ == "__main__":
    sys.exit(main())
