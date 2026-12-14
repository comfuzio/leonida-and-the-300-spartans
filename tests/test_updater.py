"""Version comparison, release check, zip and git update paths (local only, no network)."""

import io
import subprocess
import sys
import tarfile
import zipfile
from types import SimpleNamespace as NS

import pytest

import updater
from version import __version__, is_newer, is_prerelease, parse_version, version_key


def test_versions():
    assert parse_version("v0.4.0") == (0, 4, 0) == parse_version("0.4")
    assert parse_version("1.2.3-beta") == (1, 2, 3)
    assert parse_version("nonsense") == (0,)
    assert is_newer("v99.0.0") and not is_newer(__version__) and not is_newer("0.0.1")
    assert is_newer("0.10.0", "0.9.9")


def test_test_build_versions():
    # the final release is newer than its test builds, and test builds are ordered
    assert is_newer("0.6.2", "0.6.2-beta.1")
    assert is_newer("0.6.2-beta.2", "0.6.2-beta.1") and is_newer("0.6.2-beta.10", "0.6.2-beta.9")
    assert is_newer("0.6.2-rc.1", "0.6.2-beta.3") and is_newer("0.6.2-beta.1", "0.6.2-alpha.4")
    assert is_newer("0.6.2-beta.1", "0.6.1") and not is_newer("0.6.2-beta.1", "0.6.2")
    assert not is_newer("v0.6.2-beta.1", "0.6.2-beta.1")
    assert version_key("0.6.2b1") == version_key("0.6.2-beta.1")
    assert is_prerelease("v0.6.2-beta.1") and is_prerelease("1.0.0-rc2")
    assert not is_prerelease("0.6.2") and not is_prerelease("0.6.2+local")


class FakeClient:
    def __init__(self, status, payload=None, headers=None, url=None):
        self.url = url or updater.API_LATEST
        self.resp = NS(status_code=status, headers=headers or {}, json=lambda: payload,
                       raise_for_status=lambda: None)

    def get(self, url):
        assert url == self.url
        return self.resp


def test_check_latest():
    rel = updater.check_latest(FakeClient(200, {"tag_name": "v99.1.0", "name": "Big one", "body": "notes",
                                                "html_url": "https://github.com/x", "published_at": "2027-01-02T00:00:00Z",
                                                "zipball_url": "https://api.github.com/repos/x/zipball/v99.1.0"}))
    assert rel.version == "99.1.0" and rel.newer and rel.published == "2027-01-02"
    assert updater.check_latest(FakeClient(404)) is None
    with pytest.raises(updater.UpdateError, match="rate limit"):
        updater.check_latest(FakeClient(403, headers={"x-ratelimit-remaining": "0"}))
    assert not rel.prerelease


def _listing(*rels):
    return [{"tag_name": t, "name": t, "draft": d, "prerelease": p, "html_url": f"https://github.com/x/{t}",
             "assets": [{"name": f"Leonida-{t[1:]}-windows-x64.zip", "browser_download_url": f"https://github.com/{t}"}]}
            for t, p, d in rels]


def test_check_latest_with_test_builds():
    url = updater.API_RELEASES
    # newest test build wins over an older stable release; drafts are never offered
    rel = updater.check_latest(FakeClient(200, _listing(("v98.0.0", False, False), ("v98.1.0-beta.2", True, False),
                                                        ("v98.1.0-beta.1", True, False), ("v99.0.0", True, True)),
                                          url=url), include_beta=True)
    assert rel.version == "98.1.0-beta.2" and rel.prerelease and rel.newer
    assert "Leonida-98.1.0-beta.2-windows-x64.zip" in rel.assets
    # once the final is out it beats its test builds, whatever order GitHub lists them in
    rel = updater.check_latest(FakeClient(200, _listing(("v98.1.0-beta.2", True, False), ("v98.1.0", False, False)),
                                          url=url), include_beta=True)
    assert rel.version == "98.1.0" and not rel.prerelease
    assert updater.check_latest(FakeClient(200, [], url=url), include_beta=True) is None
    assert updater.check_latest(FakeClient(200, _listing(("v99.0.0", True, True)), url=url), include_beta=True) is None
    with pytest.raises(updater.UpdateError, match="rate limit"):
        updater.check_latest(FakeClient(403, headers={"x-ratelimit-remaining": "0"}, url=url), include_beta=True)


def _zip(files: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in files.items():
            zf.writestr("comfuzio-leonida-abc123/" + name, data)
    return buf.getvalue()


def test_apply_zip_backs_up_and_skips_venv(tmp_path):
    app, bak = tmp_path / "app", tmp_path / "bak"
    (app / ".venv").mkdir(parents=True)
    (app / "app.py").write_text("old")
    (app / "same.py").write_text("same")
    (app / "local_only.txt").write_text("mine")
    changed = updater.apply_zip(_zip({"app.py": b"new", "same.py": b"same", "pkg/new.py": b"x",
                                      ".venv/evil.py": b"no"}), app, bak, lambda m: None)
    assert sorted(changed) == ["app.py", "pkg/new.py"]
    assert (app / "app.py").read_text() == "new" and (bak / "app.py").read_text() == "old"
    assert not (app / ".venv" / "evil.py").exists() and (app / "local_only.txt").exists()


def test_apply_zip_rejects_path_escape(tmp_path):
    with pytest.raises(updater.UpdateError, match="Unsafe"):
        updater.apply_zip(_zip({"../../escape.py": b"x"}), tmp_path / "app", tmp_path / "bak", lambda m: None)
    assert not (tmp_path / "escape.py").exists()


def test_download_only_from_github():
    with pytest.raises(updater.UpdateError, match="Refusing"):
        updater.download_zip("https://evil.example/x.zip")
    with pytest.raises(updater.UpdateError, match="Refusing"):
        updater.download_zip("http://github.com/x.zip")


def _git(cwd, *args):
    subprocess.run([updater._git(), "-c", "user.name=t", "-c", "user.email=t@example.invalid", *args],
                   cwd=cwd, check=True, capture_output=True)


@pytest.fixture
def clone(tmp_path):
    if not (__import__("shutil").which("git") or sys.platform == "win32"):
        pytest.skip("git not installed")
    origin, work, clone = tmp_path / "origin.git", tmp_path / "work", tmp_path / "clone"
    _git(tmp_path, "init", "--bare", "-b", "main", str(origin))
    _git(tmp_path, "clone", str(origin), str(work))
    (work / "app.py").write_text("v1")
    _git(work, "add", ".")
    _git(work, "commit", "-m", "v1")
    _git(work, "push", "origin", "HEAD:main")
    _git(tmp_path, "clone", str(origin), str(clone))
    (work / "app.py").write_text("v2")
    _git(work, "commit", "-am", "v2")
    _git(work, "tag", "v9.0.0")
    _git(work, "push", "origin", "HEAD:main", "--tags")
    return clone


def test_git_update_fast_forwards_to_tag(clone):
    assert updater.install_kind(clone) == "git" and updater.git_blocker(clone) is None
    updater.apply_git("v9.0.0", clone, lambda m: None)
    assert (clone / "app.py").read_text() == "v2"


def test_git_update_refuses_local_changes(clone):
    (clone / "app.py").write_text("my edit")
    assert "uncommitted" in updater.git_blocker(clone)
    with pytest.raises(updater.UpdateError):
        updater.apply_git("v9.0.0", clone, lambda m: None)
    assert (clone / "app.py").read_text() == "my edit"


def test_release_assets_and_build_url():
    from version import asset_name
    name = asset_name("9.0.0")
    rel = updater.check_latest(FakeClient(200, {"tag_name": "v9.0.0", "assets": [
        {"name": name, "browser_download_url": "https://github.com/x/releases/download/v9.0.0/" + name,
         "state": "uploaded"},
        {"name": "Leonida-9.0.0-linux-x64.zip", "browser_download_url": "https://github.com/x/l.zip"}]}))
    assert rel.build_url().endswith(name)
    assert asset_name("1.2.3", "windows", "arm64") == "Leonida-1.2.3-windows-arm64.zip"


def _fake_build(folder, marker: str):
    from version import exe_name
    (folder / "_internal").mkdir(parents=True)
    (folder / exe_name()).write_text(f"exe {marker}")
    (folder / "_internal" / "core.dll").write_text(f"core {marker}")
    return folder


def test_stage_build(tmp_path, monkeypatch):
    from version import asset_name
    monkeypatch.setattr(updater, "DATA_DIR", tmp_path / "data")
    app = _fake_build(tmp_path / "app" / "Leonida", "old")
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Leonida/" + __import__("version").exe_name(), "exe new")
        zf.writestr("Leonida/_internal/core.dll", "core new")
    monkeypatch.setattr(updater, "download_zip", lambda url, client=None: buf.getvalue())
    rel = updater.Release("9.0.0", "v9.0.0", "", "", "", "", assets={asset_name("9.0.0"): "https://github.com/a"})
    new = updater.stage_build(rel, app)
    assert (new / __import__("version").exe_name()).read_text() == "exe new"
    with pytest.raises(updater.UpdateError, match="does not look like"):
        updater.stage_build(rel, tmp_path)  # not a build folder: never touched
    with pytest.raises(updater.UpdateError, match="no Leonida|has no"):
        updater.stage_build(updater.Release("9.0.0", "v9.0.0", "", "", "", ""), app)


@pytest.mark.skipif(sys.platform != "win32", reason="Windows PowerShell swap script")
def test_frozen_swap_script_really_runs(tmp_path):
    app = _fake_build(tmp_path / "Leonida", "old")
    (app / "_internal" / "stale.dll").write_text("removed upstream")
    (app / "notes-the-user-kept.txt").write_text("keep me")
    new = _fake_build(tmp_path / "staging" / "9.0.0" / "Leonida", "new")
    backup, log = tmp_path / "backup", tmp_path / "update.log"
    script = tmp_path / "u.ps1"
    script.write_text(updater.frozen_update_script(app, new, backup, 0, log, start_app=False), encoding="utf-8-sig")
    p = subprocess.run(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)],
                       capture_output=True, text=True, errors="replace", timeout=120)
    assert p.returncode == 0, p.stdout + p.stderr
    assert (app / "Leonida.exe").read_text() == "exe new"
    assert (app / "_internal" / "core.dll").read_text() == "core new"
    assert not (app / "_internal" / "stale.dll").exists()  # _internal is mirrored
    assert (app / "notes-the-user-kept.txt").read_text() == "keep me"  # nothing else deleted
    assert (backup / "Leonida.exe").read_text() == "exe old" and (backup / "_internal" / "stale.dll").exists()
    assert not (tmp_path / "staging" / "9.0.0").exists() and "Update finished" in log.read_text(encoding="utf-8-sig",
                                                                                                errors="replace")


def test_run_plan_files_install(tmp_path, monkeypatch):
    app = tmp_path / "app"
    app.mkdir()
    (app / "app.py").write_text("old")
    monkeypatch.setattr(updater, "DATA_DIR", tmp_path / "data")
    monkeypatch.setattr(updater, "download_zip", lambda url: _zip({"app.py": b"new"}))
    monkeypatch.setattr(updater, "_wait_for_exit", lambda pid: True)
    logs = []
    updater.run_plan({"tag": "v9.0.0", "version": "9.0.0", "zip_url": "https://api.github.com/z", "kind": "files",
                      "app_dir": str(app), "python": "python", "parent_pid": 0, "from_version": "0.4.0"},
                     logs.append)
    assert (app / "app.py").read_text() == "new" and logs[-1] == "Update finished."
    assert (tmp_path / "data" / "update-backup" / "0.4.0" / "app.py").read_text() == "old"


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX shell swap script")
def test_frozen_swap_script_sh_really_runs(tmp_path):
    app = _fake_build(tmp_path / "Leonida", "old")
    (app / "_internal" / "stale.so").write_text("removed upstream")
    (app / "notes-the-user-kept.txt").write_text("keep me")
    new = _fake_build(tmp_path / "staging" / "9.0.0" / "Leonida", "new")
    (new / "Leonida").chmod(0o755)
    backup, log = tmp_path / "backup", tmp_path / "update.log"
    script = tmp_path / "u.sh"
    script.write_text(updater.frozen_update_script_sh(app, new, backup, 0, log, start_app=False))
    p = subprocess.run(["/bin/sh", str(script)], capture_output=True, text=True, timeout=60)
    assert p.returncode == 0, log.read_text()
    assert (app / "Leonida").read_text() == "exe new" and (app / "Leonida").stat().st_mode & 0o111
    assert not (app / "_internal" / "stale.so").exists() and (app / "notes-the-user-kept.txt").exists()
    assert (backup / "Leonida").read_text() == "exe old" and "Update finished" in log.read_text()


def test_extract_tar_keeps_exec_bit_and_blocks_escape(tmp_path):
    def tgz(entries):
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            for name, data, mode in entries:
                info = tarfile.TarInfo(name)
                info.size, info.mode = len(data), mode
                tf.addfile(info, io.BytesIO(data))
        return buf.getvalue()

    root = (tmp_path / "x").resolve()
    root.mkdir()
    updater._extract(tgz([("Leonida/Leonida", b"bin", 0o755)]), root)
    assert (root / "Leonida" / "Leonida").read_bytes() == b"bin"
    if sys.platform != "win32":
        assert (root / "Leonida" / "Leonida").stat().st_mode & 0o100
    with pytest.raises(updater.UpdateError, match="Unsafe"):
        updater._extract(tgz([("../evil", b"x", 0o644)]), root)

def test_git_output_is_read_as_utf8(tmp_path):
    """Non-ASCII git output (an em dash, Greek) must not depend on the Windows code page."""
    _git(tmp_path, "init", "-q")
    _git(tmp_path, "commit", "-q", "--allow-empty", "-m", "Fix — Ελλάδα ✓")
    lines = []
    out = updater._run([updater._git(), "log", "-1", "--format=%s"], tmp_path, lines.append)
    assert out == "Fix — Ελλάδα ✓"
