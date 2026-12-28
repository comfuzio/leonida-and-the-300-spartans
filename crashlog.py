"""Crash and freeze diagnostics, written to the log folder as crash.log.

* Native crashes (a driver or C library such as SDL taking the process down) leave a Python traceback
  of every thread, via ``faulthandler``.
* Uncaught Python errors, on the GUI thread or any other thread, are written with their traceback.
* A watchdog notices when the window stops responding (GUI thread busy for ``FREEZE_S`` seconds) and
  writes what every thread was doing at that moment - the usual way to find out why a click "did
  nothing" before Windows killed the app.

Nothing here leaves the PC; the user can attach crash.log to a bug report.
"""

from __future__ import annotations

import faulthandler
import logging
import sys
import threading
import time
import traceback
from pathlib import Path

log = logging.getLogger(__name__)

FREEZE_S = 10.0
MAX_BYTES = 2_000_000  # of crash.log: an error in every tick of a timer would fill the disk overnight
LOG_BYTES = 10_000_000  # of a session log; the part before is kept as well, everything older is dropped
_file = None
_path: Path | None = None


def install(log_dir: Path) -> Path | None:
    """Start writing crash.log in ``log_dir``. Safe to call once at startup; never raises."""
    global _file, _path
    try:
        log_dir.mkdir(parents=True, exist_ok=True)
        _path = log_dir / "crash.log"
        if _path.exists() and _path.stat().st_size > MAX_BYTES // 2:
            _path.replace(log_dir / "crash.old.log")
        _file = open(_path, "a", encoding="utf-8", buffering=1)  # kept open: faulthandler writes on crash
        _file.write(f"\n=== Leonida started {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n")
        faulthandler.enable(file=_file, all_threads=True)
    except OSError as exc:
        log.warning("crash log unavailable: %s", exc)
        return None
    sys.excepthook = _excepthook
    threading.excepthook = lambda args: _write_exc(f"thread {args.thread.name if args.thread else '?'}",
                                                   args.exc_type, args.exc_value, args.exc_traceback)
    return _path


def _excepthook(exc_type, exc, tb) -> None:
    _write_exc("main thread", exc_type, exc, tb)
    sys.__excepthook__(exc_type, exc, tb)


def _write_exc(where: str, exc_type, exc, tb) -> None:
    if _file is None or exc_type is None:
        return
    try:
        if _file.tell() > MAX_BYTES:
            return
        _file.write(f"\n--- {time.strftime('%H:%M:%S')} uncaught error in {where} ---\n")
        _file.write("".join(traceback.format_exception(exc_type, exc, tb)))
    except Exception:  # noqa: BLE001 - never let crash logging crash
        pass


def dump_threads(reason: str) -> None:
    """Write the current stack of every thread (used by the freeze watchdog)."""
    if _file is None:
        return
    try:
        if _file.tell() > MAX_BYTES:
            return
        _file.write(f"\n--- {time.strftime('%H:%M:%S')} {reason} - what every thread was doing ---\n")
        faulthandler.dump_traceback(file=_file, all_threads=True)
        _file.flush()
    except Exception:  # noqa: BLE001 - the disk may be full; there is no other place to say it
        pass


class SessionLog:
    """The text file with everything the window's log says. At ``max_bytes`` it is renamed to ``*.1.log`` and
    started anew, so a session never takes more than twice that."""

    def __init__(self, path: Path, max_bytes: int = LOG_BYTES) -> None:
        self.path, self.max_bytes = path, max_bytes
        self._file = open(path, "a", encoding="utf-8", buffering=1)

    def write(self, text: str) -> None:
        if self._file.tell() > self.max_bytes:
            self._file.close()
            try:
                self.path.replace(self.path.with_suffix(".1.log"))
            except OSError:  # somebody reads it just now: go on in the same file, and try again much later
                self.max_bytes *= 2
            self._file = open(self.path, "a", encoding="utf-8", buffering=1)
        self._file.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')}  {text}\n")

    def close(self) -> None:
        self._file.close()


class FreezeWatchdog:
    """Call ``beat()`` from the GUI thread (a QTimer); a background thread dumps all stacks once if
    the beats stop for ``freeze_s`` seconds, and logs when the window responds again."""

    def __init__(self, freeze_s: float = FREEZE_S, on_freeze=dump_threads) -> None:
        self.freeze_s = freeze_s
        self.on_freeze = on_freeze
        self._last = time.monotonic()
        self._frozen_since: float | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="FreezeWatchdog", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def beat(self) -> None:
        self._last = time.monotonic()

    def check(self, now: float) -> str:
        """'' / 'frozen' (first time) / 'recovered'. Separate from the thread for tests."""
        idle = now - self._last
        if idle >= self.freeze_s and self._frozen_since is None:
            self._frozen_since = self._last
            return "frozen"
        if idle < self.freeze_s and self._frozen_since is not None:
            self._frozen_since = None
            return "recovered"
        return ""

    def _run(self) -> None:
        while not self._stop.wait(1.0):
            state = self.check(time.monotonic())
            if state == "frozen":
                self.on_freeze(f"window not responding for {self.freeze_s:g} s")
            elif state == "recovered" and _file is not None:
                try:
                    _file.write(f"--- {time.strftime('%H:%M:%S')} window responding again ---\n")
                except Exception:  # noqa: BLE001 - as above: only the note about the freeze is missing
                    pass
