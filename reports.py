"""Session reports: what was targeted, collected, skipped (already had it), picked up by chance,
which trophies popped, what Claude cost, and which guides were used.

Each session writes ``report.html`` (self-contained, opens in any browser), ``report.md`` and the
screenshots of each find into %LOCALAPPDATA%\\Leonida\\reports\\<timestamp>\\. ``progress_report``
writes an all-time overview from the ProgressStore.
"""

from __future__ import annotations

import html
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

from progress import DATA_DIR, ProgressStore

REPORTS_DIR = DATA_DIR / "reports"

_EVENT_LABEL = {"collected": "Collected", "already_collected": "Already had it", "not_found": "Not found",
                "incidental": "Picked up on the way", "trophy": "Trophy / achievement", "skipped": "Skipped",
                "care": "Character care", "switch": "Character switch"}


@dataclass
class Event:
    t: float
    kind: str  # collected | already_collected | not_found | incidental | trophy | skipped
    name: str
    detail: str = ""
    image: str = ""  # file name inside the report folder


@dataclass
class SessionRecorder:
    title: str = ""
    model: str = ""
    dry_run: bool = True
    started: float = field(default_factory=time.time)
    ended: float | None = None
    events: list[Event] = field(default_factory=list)
    guides: list[tuple[str, str]] = field(default_factory=list)  # (title, url)
    cost_usd: float = 0.0  # in the AI provider's currency (see ``currency``)
    calls: int = 0
    saved_calls: int = 0  # AI calls that were not needed (estimate)
    currency: str = "$"
    folder: Path = field(default_factory=lambda: REPORTS_DIR / time.strftime("%Y%m%d-%H%M%S"))
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def add(self, kind: str, name: str, detail: str = "", jpeg: bytes | None = None) -> Event:
        ev = Event(time.time(), kind, name, detail)
        if jpeg:
            try:
                self.folder.mkdir(parents=True, exist_ok=True)
                ev.image = f"{len(self.events) + 1:03d}-{kind}.jpg"
                (self.folder / ev.image).write_bytes(jpeg)
            except OSError:
                ev.image = ""
        with self._lock:
            self.events.append(ev)
        return ev

    def add_guide(self, title: str, url: str) -> None:
        if url and all(u != url for _, u in self.guides):
            self.guides.append((title, url))

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for e in self.events:
            out[e.kind] = out.get(e.kind, 0) + 1
        return out

    # ---------------------------------------------------------------- output
    def write(self, store: ProgressStore | None = None) -> Path:
        self.ended = self.ended or time.time()
        self.folder.mkdir(parents=True, exist_ok=True)
        (self.folder / "report.md").write_text(self.markdown(store), encoding="utf-8")
        path = self.folder / "report.html"
        path.write_text(self.html(store), encoding="utf-8")
        return path

    def _duration(self) -> str:
        secs = int((self.ended or time.time()) - self.started)
        return f"{secs // 3600}h {secs % 3600 // 60:02d}m" if secs >= 3600 else f"{secs // 60}m {secs % 60:02d}s"

    def markdown(self, store: ProgressStore | None = None) -> str:
        c = self.counts()
        lines = [f"# Leonida session report: {self.title or 'session'}", "",
                 f"- Started: {time.strftime('%Y-%m-%d %H:%M', time.localtime(self.started))}  ·  "
                 f"Duration: {self._duration()}",
                 f"- Mode: {'dry run' if self.dry_run else 'live input'}  ·  Model: {self.model}  ·  "
                 f"AI calls: {self.calls} ({self.saved_calls} saved)  ·  Est. cost: {self.currency}{self.cost_usd:.3f}",
                 f"- Collected: {c.get('collected', 0)}  ·  Already had: {c.get('already_collected', 0)}  ·  "
                 f"Picked up on the way: {c.get('incidental', 0)}  ·  Trophies: {c.get('trophy', 0)}  ·  "
                 f"Not found: {c.get('not_found', 0)}", "", "## Timeline", ""]
        if not self.events:
            lines.append("_Nothing recorded._")
        for e in self.events:
            ts = time.strftime("%H:%M:%S", time.localtime(e.t))
            img = f" ![]({e.image})" if e.image else ""
            lines.append(f"- `{ts}` **{_EVENT_LABEL.get(e.kind, e.kind)}**: {e.name}"
                         + (f" - {e.detail}" if e.detail else "") + img)
        if self.guides:
            lines += ["", "## Guides used", ""] + [f"- [{t}]({u})" for t, u in self.guides]
        if store is not None:
            lines += ["", "## All-time progress", ""] + [f"- {k}: {v}" for k, v in sorted(store.summary().items())]
        return "\n".join(lines) + "\n"

    def html(self, store: ProgressStore | None = None) -> str:
        c = self.counts()
        tiles = [("Collected", c.get("collected", 0)), ("Already had", c.get("already_collected", 0)),
                 ("On the way", c.get("incidental", 0)), ("Trophies", c.get("trophy", 0)),
                 ("Not found", c.get("not_found", 0)), ("AI cost", f"{self.currency}{self.cost_usd:.2f}")]
        rows = "".join(
            f"<tr class='{e.kind}'><td>{time.strftime('%H:%M:%S', time.localtime(e.t))}</td>"
            f"<td><span class='tag'>{html.escape(_EVENT_LABEL.get(e.kind, e.kind))}</span></td>"
            f"<td><b>{html.escape(e.name)}</b><div class='d'>{html.escape(e.detail)}</div></td>"
            f"<td>{f'<a href={html.escape(e.image)!r}><img src={html.escape(e.image)!r}></a>' if e.image else ''}"
            f"</td></tr>" for e in self.events) or "<tr><td colspan=4>Nothing recorded.</td></tr>"
        guides = "".join(f"<li><a href='{html.escape(u)}'>{html.escape(t)}</a></li>" for t, u in self.guides)
        alltime = ""
        if store is not None:
            alltime = "<h2>All-time progress</h2><ul>" + "".join(
                f"<li>{html.escape(k)}: <b>{v}</b></li>" for k, v in sorted(store.summary().items())) + "</ul>"
        meta = (f"{time.strftime('%Y-%m-%d %H:%M', time.localtime(self.started))} · {self._duration()} · "
                f"{'dry run' if self.dry_run else 'live input'} · {html.escape(self.model)} · {self.calls} calls ({self.saved_calls} saved)")
        return _PAGE.format(title=html.escape(self.title or "Session"), meta=meta,
                            tiles="".join(f"<div class='tile'><div class='v'>{v}</div><div class='k'>{k}</div></div>"
                                          for k, v in tiles),
                            timeline=("<h2>Timeline</h2><table><tr><th>Time</th><th>Event</th><th>Item</th>"
                                      f"<th>Screenshot</th></tr>{rows}</table>"),
                            guides=f"<h2>Guides used</h2><ul>{guides}</ul>" if guides else "",
                            alltime=alltime)


def progress_report(store: ProgressStore) -> Path:
    """All-time overview of everything recorded as collected/unlocked."""
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    recs = sorted(store.records.values(), key=lambda r: (r.kind, r.name.lower()))
    rows = "".join(f"<tr class='{'collected' if r.done else 'not_found'}'><td>{html.escape(r.kind)}</td>"
                   f"<td><b>{html.escape(r.name)}</b></td><td>{html.escape(r.status.replace('_', ' '))}"
                   f"{' ' + html.escape(r.note) if r.kind == 'trophy' and r.note else ''}</td>"
                   f"<td>{html.escape(r.how)}</td><td>{html.escape(r.at)}</td></tr>" for r in recs) \
        or "<tr><td colspan=5>Nothing recorded yet.</td></tr>"
    tiles = "".join(f"<div class='tile'><div class='v'>{v}</div><div class='k'>{html.escape(k)}</div></div>"
                    for k, v in sorted(store.summary().items()))
    table = ("<h2>Records</h2><table><tr><th>Kind</th><th>Name</th><th>Status</th><th>How</th><th>When</th></tr>"
             f"{rows}</table>")
    page = _PAGE.format(title=f"{html.escape(store.game)} progress", meta=time.strftime("%Y-%m-%d %H:%M"),
                        tiles=tiles, timeline="", guides="", alltime=table)
    path = REPORTS_DIR / "progress.html"
    path.write_text(page, encoding="utf-8")
    return path


_PAGE = """<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Leonida · {title}</title>
<style>
body{{background:#0b0d12;color:#e7e9ee;font:15px/1.5 "Segoe UI",system-ui,sans-serif;margin:0;padding:32px;max-width:1100px}}
h1{{margin:0 0 4px;font-size:24px}}h2{{margin-top:32px;font-size:17px;color:#8a91a3;text-transform:uppercase;letter-spacing:1px}}
.meta{{color:#8a91a3}}a{{color:#2dd4bf}}
.tiles{{display:flex;flex-wrap:wrap;gap:12px;margin-top:20px}}
.tile{{background:#12151c;border:1px solid #252b37;border-radius:12px;padding:14px 18px;min-width:120px}}
.tile .v{{font-size:24px;font-weight:700}}.tile .k{{color:#8a91a3;font-size:12px}}
table{{border-collapse:collapse;width:100%;margin-top:8px}}td,th{{padding:8px 10px;border-bottom:1px solid #252b37;text-align:left;vertical-align:top}}
th{{color:#8a91a3;font-weight:600}}.d{{color:#8a91a3;font-size:13px}}img{{max-width:220px;border-radius:8px}}
.tag{{font-size:12px;font-weight:700;padding:2px 8px;border-radius:9px;background:#20252f;white-space:nowrap}}
.collected .tag{{color:#22c55e}}.already_collected .tag{{color:#60a5fa}}.incidental .tag{{color:#2dd4bf}}
.trophy .tag{{color:#f59e0b}}.not_found .tag{{color:#ef4444}}
</style></head><body>
<h1>{title}</h1><div class="meta">{meta}</div>
<div class="tiles">{tiles}</div>
{timeline}
{guides}{alltime}
</body></html>
"""
