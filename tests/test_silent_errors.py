"""What cannot be read or saved is said, and nothing of the user's is overwritten because of it."""

import ast
import json
import logging
from pathlib import Path

import pytest
from keyring.errors import PasswordDeleteError

import secrets_store
from footage import Label, Recording
from lab import load_runs
from progress import ProgressStore

ROOT = Path(__file__).resolve().parent.parent


def test_every_error_that_is_ignored_says_why():
    """``except ...: pass`` (or continue) needs a comment in the code, or a line in the log."""
    silent = []
    for path in sorted(ROOT.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        lines = text.splitlines()
        for node in ast.walk(ast.parse(text)):
            if isinstance(node, ast.ExceptHandler) and all(isinstance(b, (ast.Pass, ast.Continue)) for b in node.body):
                if not any("#" in line for line in lines[node.lineno - 1:node.body[-1].lineno]):
                    silent.append(f"{path.name}:{node.lineno}")
    assert silent == []


@pytest.fixture
def progress(tmp_path):
    p = tmp_path / "progress.json"
    store = ProgressStore(p)
    store.save()
    data = json.loads(p.read_text(encoding="utf-8"))
    data["records"] = {"a": {"name": "A"}, "b": {"name": "B", "from a newer version": 1}, "c": {"no name": 1}, "d": 5}
    p.write_text(json.dumps(data), encoding="utf-8")
    return p


def test_progress_of_another_version_is_read_as_far_as_possible(progress, caplog):
    before = progress.read_text(encoding="utf-8")
    store = ProgressStore(progress)
    assert sorted(store.records) == ["a", "b"] and "c, d" in caplog.text
    store.save()
    assert progress.with_suffix(".damaged.json").read_text(encoding="utf-8") == before


@pytest.mark.parametrize("text", ("{half a fi", "[]", '{"records": 7}'))
def test_a_damaged_progress_file_is_kept(tmp_path, caplog, text):
    p = tmp_path / "progress.json"
    p.write_text(text, encoding="utf-8")
    store = ProgressStore(p)
    store.save()
    assert store.records == {} and "damaged" in caplog.text
    assert p.with_suffix(".damaged.json").read_text(encoding="utf-8") == text


def test_the_first_start_is_no_error(tmp_path, caplog):
    assert ProgressStore(tmp_path / "progress.json").records == {} and not caplog.records


def test_progress_that_cannot_be_saved_is_said_once(tmp_path, caplog):
    (tmp_path / "file").write_text("x", encoding="utf-8")
    store = ProgressStore(tmp_path / "file" / "progress.json")  # its folder is a file
    caplog.clear()
    store.save()
    store.save()
    assert caplog.text.count("could not be saved") == 1


def test_damaged_labels_and_runs(tmp_path, caplog):
    caplog.set_level(logging.WARNING)
    (tmp_path / "meta.json").write_text(json.dumps({"provider": "claude", "model": "m"}), encoding="utf-8")
    labels = tmp_path / "labels.json"
    labels.write_text(json.dumps({"1": {"note": "one"}, "x": {}, "2": {"note": "two"}, "3": {"what": 1}}), encoding="utf-8")
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "bad.jsonl").write_text("nothing\n", encoding="utf-8")
    rec = Recording.load(tmp_path)
    assert rec.labels == {1: Label(note="one"), 2: Label(note="two")}
    assert (tmp_path / "labels.damaged.json").read_text(encoding="utf-8") == labels.read_text(encoding="utf-8")
    load_runs(rec)
    assert "bad.jsonl" in caplog.text


@pytest.mark.parametrize("left", (None, "sk-ant-still-there"))
def test_a_key_that_cannot_be_deleted(monkeypatch, left):
    def fail(*_):
        raise PasswordDeleteError("no")

    monkeypatch.setattr(secrets_store.keyring, "delete_password", fail)
    monkeypatch.setattr(secrets_store.keyring, "get_password", lambda *_: left)
    if left is None:
        secrets_store.delete_key()  # there was none
    else:
        with pytest.raises(PasswordDeleteError):
            secrets_store.delete_key()
