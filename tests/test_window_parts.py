"""The window's methods are in several files (window_*.py). They have to work together like one class."""

import ast
import sys
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
FILES = ("app.py", *sorted(p.name for p in ROOT.glob("window_*.py")))


def test_no_part_hides_a_method_of_another():
    seen = {}
    for name in FILES:
        for c in ast.parse((ROOT / name).read_text(encoding="utf-8")).body:
            if isinstance(c, ast.ClassDef) and (c.name.endswith("Part") or c.name == "MainWindow"):
                for f in c.body:
                    if isinstance(f, ast.FunctionDef):
                        assert f.name not in seen, f"{f.name} is in {name} and in {seen[f.name]}"
                        seen[f.name] = name
    assert len(seen) > 100


def test_answers_of_other_threads_arrive_in_the_windows_thread(tmp_path, monkeypatch):
    from PySide6.QtCore import QSettings
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QMessageBox

    import app
    QApplication.instance() or QApplication([])
    monkeypatch.setattr(app.MainWindow, "_start_preview", lambda self: None)
    monkeypatch.setattr(app, "QSettings", lambda *a: QSettings(str(tmp_path / "s.ini"), QSettings.Format.IniFormat))
    for box in ("exec", "warning", "information", "critical", "question"):
        monkeypatch.setattr(QMessageBox, box, lambda *a, **k: QMessageBox.StandardButton.No)
    w = app.MainWindow()
    wanted = {"on_key_tested", "on_guide_done", "on_lab_done", "on_models_done", "on_update_checked"}
    here, elsewhere = set(), set()

    def report():
        b = w.bridge
        b.key_test.emit(False, "x")
        b.guide_done.emit(None, "x")
        b.lab_done.emit(None, "x")
        b.models_done.emit([], "x")
        b.update_checked.emit(None, "x", False)

    def note(into):
        return lambda frame, event, _arg: into.add(frame.f_code.co_name) if event == "call" else None
    try:
        threading.setprofile(note(elsewhere))
        t = threading.Thread(target=report)
        t.start()
        threading.setprofile(None)
        t.join(10)
        before = sys.getprofile()
        sys.setprofile(note(here))
        try:
            QTest.qWait(300)
        finally:
            sys.setprofile(before)
        assert wanted <= here and not wanted & elsewhere, (wanted - here, wanted & elsewhere)
    finally:
        w.close()


@pytest.mark.parametrize("name", FILES)
def test_a_part_can_be_imported_alone(name):
    __import__(name[:-3])
