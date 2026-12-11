"""Crash log and freeze watchdog."""

import threading

import crashlog


def test_watchdog_reports_freeze_once_and_recovery():
    seen = []
    w = crashlog.FreezeWatchdog(freeze_s=5.0, on_freeze=seen.append)
    w._last = 100.0
    assert w.check(103.0) == ""
    assert w.check(105.5) == "frozen"
    assert w.check(110.0) == ""  # only once per freeze
    w._last = 111.0
    assert w.check(111.5) == "recovered" and w.check(112.0) == ""


def test_install_writes_thread_errors_and_stack_dumps(tmp_path, monkeypatch):
    monkeypatch.setattr(crashlog, "_file", None)
    old_hook, old_thread_hook = crashlog.sys.excepthook, threading.excepthook
    try:
        path = crashlog.install(tmp_path)
        assert path == tmp_path / "crash.log"

        def boom():
            raise RuntimeError("copilot exploded")
        t = threading.Thread(target=boom, name="Copilot")
        t.start()
        t.join()
        crashlog.dump_threads("window not responding for 10 s")
        text = path.read_text(encoding="utf-8")
        assert "uncaught error in thread Copilot" in text and "copilot exploded" in text
        assert "window not responding" in text and "most recent call first" in text  # faulthandler stack dump
    finally:
        crashlog.faulthandler.disable()
        if crashlog._file is not None:
            crashlog._file.close()
        crashlog._file = None
        crashlog.sys.excepthook, threading.excepthook = old_hook, old_thread_hook
