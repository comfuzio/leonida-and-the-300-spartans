"""Check GitHub Releases for a newer Leonida and update in place - only when the user says so.

* ``check_latest()`` asks the GitHub API for the latest published release of comfuzio's repository
  (no login, nothing about you is sent beyond a generic User-Agent). With ``include_beta=True`` it
  also considers test builds (GitHub pre-releases, tagged like ``v0.6.2-beta.1``) and returns
  whichever is newest; drafts are never offered.
* ``launch_update()`` starts this file as a separate helper in its own console window and the app
  quits. The helper waits for the app to close (Windows keeps loaded files such as PySide6 locked),
  then updates:
    - git checkout: ``git fetch --tags`` + fast-forward to the release tag (refused if you have local
      changes or are not on main, so a developer's work is never touched);
    - downloaded copy: downloads the release zip from GitHub, backs up every file it replaces to
      %LOCALAPPDATA%\\Leonida\\update-backup\\<old version>\\, and copies the new files in
      (``.venv`` and your data are never touched);
  then installs the requirements into the same Python environment and starts Leonida again.
  Every step is printed in the console and logged to %LOCALAPPDATA%\\Leonida\\logs\\update-*.log.
"""

from __future__ import annotations

import io
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

from version import APP_NAME, REPO, __version__, asset_name, exe_name, is_newer, version_key

# Packaged build: the folder holding Leonida.exe. Source install: the folder holding this file.
APP_DIR = Path(sys.executable).resolve().parent if getattr(sys, "frozen", False) else Path(__file__).resolve().parent
from paths import DATA_DIR  # noqa: E402 - per-OS data folder
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
API_RELEASES = f"https://api.github.com/repos/{REPO}/releases?per_page=30"
_ALLOWED_HOSTS = ("api.github.com", "codeload.github.com", "github.com", "objects.githubusercontent.com",
                  "release-assets.githubusercontent.com")
_SKIP_DIRS = {".venv", "venv", ".git", "__pycache__", ".claude", ".pytest_cache"}
_HEADERS = {"Accept": "application/vnd.github+json", "User-Agent": f"Leonida-Autopilot/{__version__}",
            "X-GitHub-Api-Version": "2022-11-28"}


@dataclass
class Release:
    version: str  # "0.5.0"
    tag: str  # "v0.5.0"
    name: str
    notes: str
    url: str  # release page
    zip_url: str
    published: str = ""
    assets: dict[str, str] = field(default_factory=dict)  # file name -> download URL
    prerelease: bool = False  # a test build (GitHub pre-release)

    def build_url(self) -> str | None:
        """Download URL of the packaged build for this PC, if the release has one."""
        return self.assets.get(asset_name(self.version))

    @property
    def newer(self) -> bool:
        return is_newer(self.version)


class UpdateError(RuntimeError):
    pass


def _client(timeout: float = 20.0):
    import httpx2
    return httpx2.Client(headers=_HEADERS, follow_redirects=True, timeout=timeout)


def check_latest(client=None, include_beta: bool = False) -> Release | None:
    """The latest published release, or None if there is none yet. Stable channel: GitHub's "latest"
    (never a draft or pre-release). With ``include_beta``: the newest non-draft release, test builds
    included, so a tester on 0.6.2-beta.1 is offered beta.2 and then the final 0.6.2."""
    import httpx2
    own = client is None
    client = client or _client()
    try:
        resp = client.get(API_RELEASES if include_beta else API_LATEST)
        if resp.status_code == 404:
            return None
        if resp.status_code == 403 and resp.headers.get("x-ratelimit-remaining") == "0":
            raise UpdateError("GitHub rate limit reached - try again in an hour")
        resp.raise_for_status()
        data = resp.json()
    except httpx2.HTTPError as exc:
        raise UpdateError(f"Could not reach GitHub: {exc}") from exc
    finally:
        if own:
            client.close()
    if include_beta:
        found = [r for r in data or [] if isinstance(r, dict) and not r.get("draft") and r.get("tag_name")]
        if not found:
            return None
        data = max(found, key=lambda r: version_key(r["tag_name"]))
    return _release(data)


def _release(data: dict) -> Release:
    tag = data.get("tag_name") or ""
    assets = {a.get("name", ""): a.get("browser_download_url", "") for a in data.get("assets") or []
              if a.get("state", "uploaded") == "uploaded"}
    return Release(version=tag.lstrip("vV"), tag=tag, name=data.get("name") or tag, notes=data.get("body") or "",
                   url=data.get("html_url") or "", zip_url=data.get("zipball_url") or "",
                   published=(data.get("published_at") or "")[:10], assets=assets,
                   prerelease=bool(data.get("prerelease")))


# ------------------------------------------------------------- install kinds
def install_kind(app_dir: Path = APP_DIR) -> str:
    """'frozen' for the packaged Leonida.exe, 'git' for a clone (updated with git), 'files' for a
    downloaded source copy."""
    if getattr(sys, "frozen", False):
        return "frozen"
    has_git = bool(shutil.which("git")) or (sys.platform == "win32" and Path(_GIT_DEFAULT).exists())
    return "git" if (app_dir / ".git").exists() and has_git else "files"


_GIT_DEFAULT = r"C:\Program Files\Git\cmd\git.exe"


def _git() -> str:
    return shutil.which("git") or (_GIT_DEFAULT if sys.platform == "win32" else "git")


def _run(cmd: list[str], cwd: Path, log) -> str:
    log("$ " + " ".join(cmd))
    env = {**os.environ, "GCM_INTERACTIVE": "never", "GIT_TERMINAL_PROMPT": "0"}
    # git writes UTF-8; without an explicit encoding Python would use the Windows code page (e.g. cp1253)
    # and crash on non-ASCII output such as an em dash in a commit message.
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    out = (p.stdout + p.stderr).strip()
    if out:
        log(out)
    if p.returncode != 0:
        raise UpdateError(f"{Path(cmd[0]).name} {' '.join(cmd[1:3])} failed (exit {p.returncode})")
    return p.stdout.strip()


def git_blocker(app_dir: Path = APP_DIR) -> str | None:
    """Why a git checkout cannot be updated automatically, or None if it can."""
    try:
        branch = subprocess.run([_git(), "rev-parse", "--abbrev-ref", "HEAD"], cwd=app_dir, capture_output=True,
                                text=True, encoding="utf-8", errors="replace").stdout.strip()
        dirty = subprocess.run([_git(), "status", "--porcelain", "--untracked-files=no"], cwd=app_dir,
                               capture_output=True, text=True, encoding="utf-8", errors="replace").stdout.strip()
    except OSError as exc:
        return f"git is not available ({exc})"
    if branch != "main":
        return f"you are on branch '{branch}', not main - update it yourself with git"
    if dirty:
        return "you have uncommitted changes - commit or stash them, then update with git"
    return None


def apply_git(tag: str, app_dir: Path, log) -> None:
    blocker = git_blocker(app_dir)
    if blocker:
        raise UpdateError(blocker)
    _run([_git(), "fetch", "--tags", "origin"], app_dir, log)
    _run([_git(), "merge", "--ff-only", f"refs/tags/{tag}"], app_dir, log)


def _check_url(url: str) -> None:
    from urllib.parse import urlparse
    u = urlparse(url)
    if u.scheme != "https" or u.hostname not in _ALLOWED_HOSTS:
        raise UpdateError(f"Refusing to download from {u.hostname or url}")


def download_zip(url: str, client=None) -> bytes:
    _check_url(url)
    own = client is None
    client = client or _client(timeout=120.0)
    try:
        resp = client.get(url)
        resp.raise_for_status()
        _check_url(str(resp.url))  # after redirects too
        return resp.content
    finally:
        if own:
            client.close()


def apply_zip(data: bytes, app_dir: Path, backup_dir: Path, log) -> list[str]:
    """Copy the release files over ``app_dir``; replaced files are backed up first. Returns changed paths.
    Files that exist only locally are left alone (nothing is deleted)."""
    changed: list[str] = []
    root = app_dir.resolve()
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        members = [m for m in zf.infolist() if not m.is_dir()]
        if not members:
            raise UpdateError("The downloaded release is empty")
        for m in members:
            parts = Path(m.filename).parts[1:]  # strip GitHub's "<owner>-<repo>-<sha>/" folder
            if ".." in parts or Path(m.filename).is_absolute():
                raise UpdateError(f"Unsafe path in release: {m.filename}")
            if not parts or parts[0] in _SKIP_DIRS:
                continue
            dest = (root / Path(*parts)).resolve()
            if root not in dest.parents:  # zip-slip guard
                raise UpdateError(f"Unsafe path in release: {m.filename}")
            new = zf.read(m)
            if dest.exists():
                if dest.read_bytes() == new:
                    continue
                bak = backup_dir / Path(*parts)
                bak.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest, bak)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(new)
            changed.append("/".join(parts))
    log(f"{len(changed)} file(s) updated" + (f"; previous versions saved in {backup_dir}" if changed else ""))
    return changed


# -------------------------------------------------------- launch from the app
def launch_update(release: Release, python: str = sys.executable, app_dir: Path = APP_DIR) -> None:
    """Start the helper in its own console window; the caller must then quit the app."""
    plan = {"tag": release.tag, "version": release.version, "zip_url": release.zip_url,
            "kind": install_kind(app_dir), "app_dir": str(app_dir), "python": python, "parent_pid": os.getpid(),
            "from_version": __version__}
    plan_path = DATA_DIR / "update-plan.json"
    plan_path.parent.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2), encoding="utf-8")
    _spawn([python, str(app_dir / "updater.py"), "--apply", str(plan_path)], cwd=app_dir)


def _spawn(cmd: list[str], cwd: Path | None = None) -> None:
    """Start a helper that outlives Leonida: its own console on Windows, its own session elsewhere
    (output goes to the update log there)."""
    if sys.platform == "win32":
        subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, close_fds=True,
                         creationflags=getattr(subprocess, "CREATE_NEW_CONSOLE", 0))
    else:
        (DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
        out = open(DATA_DIR / "logs" / "update-helper.log", "a", encoding="utf-8")  # noqa: SIM115 - child owns it
        subprocess.Popen(cmd, cwd=str(cwd) if cwd else None, close_fds=True, start_new_session=True,
                         stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)


# ----------------------------------------------------- packaged (frozen) build


def stage_build(release: Release, app_dir: Path = APP_DIR, log=lambda m: None, client=None) -> Path:
    """Download and unpack the release's build for this PC next to the data folder.
    Returns the staged folder (the one holding the program). Runs inside the app, before it quits."""
    url = release.build_url()
    if not url:
        raise UpdateError(f"Release {release.version} has no {asset_name(release.version)} download for this PC")
    if not (app_dir / "_internal").is_dir() or not (app_dir / exe_name()).exists():
        raise UpdateError(f"{app_dir} does not look like a Leonida build folder - update it by hand")
    log(f"Downloading {asset_name(release.version)}…")
    data = download_zip(url, client)
    staging = DATA_DIR / "update-staging" / release.version
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    root = staging.resolve()
    _extract(data, root)
    new = root / "Leonida"
    if not (new / exe_name()).exists():
        raise UpdateError(f"The downloaded build has no {exe_name()}")
    log(f"Unpacked to {new}")
    return new


def _extract(data: bytes, root: Path) -> None:
    """Unpack a .zip (Windows builds) or .tar.gz (Linux builds, keeps permissions) into ``root``,
    refusing any entry that would land outside it."""
    def check(name: str) -> None:
        dest = (root / name).resolve()
        if root not in dest.parents and dest != root:
            raise UpdateError(f"Unsafe path in build: {name}")

    if data[:2] == b"PK":
        with zipfile.ZipFile(io.BytesIO(data)) as zf:
            for m in zf.infolist():
                check(m.filename)
            zf.extractall(root)
        return
    import tarfile
    try:
        with tarfile.open(fileobj=io.BytesIO(data), mode="r:*") as tf:
            for m in tf.getmembers():
                check(m.name)
                if m.issym() or m.islnk():
                    check(str(Path(m.name).parent / m.linkname))
            tf.extractall(root, filter="tar")
    except tarfile.TarError as exc:
        raise UpdateError(f"The downloaded build is not a valid archive: {exc}") from exc


def frozen_update_script_sh(app_dir: Path, new_dir: Path, backup_dir: Path, pid: int, log_file: Path,
                            start_app: bool = True) -> str:
    """Linux/macOS version of ``frozen_update_script``: same steps, with cp."""
    import shlex
    q = shlex.quote
    exe = q(str(app_dir / exe_name()))
    start = f"nohup {exe} >/dev/null 2>&1 &" if start_app else ": no restart"
    return f"""#!/bin/sh
exec >>{q(str(log_file))} 2>&1
echo "Leonida update: waiting for Leonida to close..."
i=0; while [ {pid} -gt 0 ] && kill -0 {pid} 2>/dev/null && [ $i -lt 120 ]; do sleep 0.5; i=$((i+1)); done
install_new() {{
  rm -rf {q(str(app_dir / '_internal'))} &&
  cp -a {q(str(new_dir / '_internal'))} {q(str(app_dir / '_internal'))} &&
  find {q(str(new_dir))} -maxdepth 1 -type f -exec cp -a {{}} {q(str(app_dir))}/ \\;
}}
restore_old() {{
  rm -rf {q(str(app_dir / '_internal'))}
  cp -a {q(str(backup_dir / '_internal'))} {q(str(app_dir / '_internal'))}
  find {q(str(backup_dir))} -maxdepth 1 -type f -exec cp -a {{}} {q(str(app_dir))}/ \\;
}}
echo "Backing up the current version..."
rm -rf {q(str(backup_dir))} && mkdir -p {q(str(backup_dir.parent))} && cp -a {q(str(app_dir))} {q(str(backup_dir))}
if [ $? -ne 0 ]; then
  echo "Backup failed - nothing was changed."; ok=1
else
  echo "Installing the new version..."
  if install_new; then ok=0; else echo "Install failed - restoring the previous version."; restore_old; ok=1; fi
fi
if [ $ok -eq 0 ]; then rm -rf {q(str(new_dir.parent))}; echo "Update finished."
else command -v notify-send >/dev/null && notify-send "Leonida update" "The update did not complete; the previous version was kept."
fi
{start}
exit $ok
"""


def frozen_update_script(app_dir: Path, new_dir: Path, backup_dir: Path, pid: int, log_file: Path,
                         start_app: bool = True) -> str:
    """PowerShell that waits for Leonida to exit, backs it up, copies the new build in, restarts it,
    and restores the backup if copying fails. Only the PyInstaller-owned ``_internal`` folder is
    mirrored (stale files removed); top-level files are copied, nothing else in the folder is deleted."""
    q = lambda p: "'" + str(p).replace("'", "''") + "'"  # noqa: E731 - PowerShell single-quoted literal
    start = f"Start-Process -FilePath (Join-Path {q(app_dir)} 'Leonida.exe')" if start_app else "# no restart"
    return f"""$ErrorActionPreference = 'Continue'
Start-Transcript -Path {q(log_file)} -Append | Out-Null
Write-Host 'Leonida update: waiting for Leonida to close...'
Wait-Process -Id {pid} -Timeout 60 -ErrorAction SilentlyContinue
Start-Sleep -Milliseconds 500
function Copy-Tree($from, $to, $mirror) {{
    # /IS /IT: copy even files robocopy thinks are unchanged (same size and time), so nothing is skipped
    $flags = @('/R:3', '/W:1', '/NFL', '/NDL', '/NJH', '/NP', '/IS', '/IT')
    if ($mirror) {{ $flags += '/MIR' }} else {{ $flags += '/LEV:1' }}
    robocopy $from $to @flags | Out-Host
    return ($LASTEXITCODE -lt 8)
}}
Write-Host 'Backing up the current version...'
$ok = (Copy-Tree {q(app_dir)} {q(backup_dir)} $true)
if ($ok) {{
    Write-Host 'Installing the new version...'
    $ok = (Copy-Tree {q(new_dir / '_internal')} {q(app_dir / '_internal')} $true) -and (Copy-Tree {q(new_dir)} {q(app_dir)} $false)
    if (-not $ok) {{
        Write-Host 'Install failed - restoring the previous version.'
        Copy-Tree {q(backup_dir / '_internal')} {q(app_dir / '_internal')} $true | Out-Null
        Copy-Tree {q(backup_dir)} {q(app_dir)} $false | Out-Null
    }}
}} else {{
    Write-Host 'Backup failed - nothing was changed.'
}}
if ($ok) {{ Remove-Item -Recurse -Force {q(new_dir.parent)} -ErrorAction SilentlyContinue; Write-Host 'Update finished.' }}
else {{ Add-Type -AssemblyName PresentationFramework; [System.Windows.MessageBox]::Show('The Leonida update did not complete. The previous version was kept. Log: {str(log_file).replace("'", "''")}', 'Leonida update') | Out-Null }}
Stop-Transcript | Out-Null
{start}
if ($ok) {{ exit 0 }} else {{ exit 1 }}
"""


def launch_frozen_update(release: Release, new_dir: Path, app_dir: Path = APP_DIR) -> Path:
    """Write and start the swap script in its own window; the caller must then quit the app."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    backup = DATA_DIR / "update-backup" / __version__
    log_file = DATA_DIR / "logs" / f"update-{stamp}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    if sys.platform == "win32":
        script = DATA_DIR / f"update-{release.version}.ps1"
        script.write_text(frozen_update_script(app_dir, new_dir, backup, os.getpid(), log_file), encoding="utf-8-sig")
        _spawn(["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script)])
    else:
        script = DATA_DIR / f"update-{release.version}.sh"
        script.write_text(frozen_update_script_sh(app_dir, new_dir, backup, os.getpid(), log_file), encoding="utf-8")
        script.chmod(0o755)
        _spawn(["/bin/sh", str(script)])
    return script


# ------------------------------------------------------------------- helper
def _wait_for_exit(pid: int, timeout: float = 60.0) -> bool:
    if pid <= 0:
        return True
    if os.name != "nt":
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                os.kill(pid, 0)  # POSIX: signal 0 only checks that the process exists
            except ProcessLookupError:
                return True
            except PermissionError:
                pass  # it exists and belongs to somebody else: go on waiting
            time.sleep(0.25)
        return False
    import ctypes
    SYNCHRONIZE = 0x00100000
    h = ctypes.windll.kernel32.OpenProcess(SYNCHRONIZE, False, pid)
    if not h:
        return True  # already gone
    try:
        return ctypes.windll.kernel32.WaitForSingleObject(h, int(timeout * 1000)) == 0
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


def _message(text: str, title: str = f"{APP_NAME} update") -> None:
    if os.name == "nt":
        import ctypes
        ctypes.windll.user32.MessageBoxW(None, text, title, 0x40)
    elif shutil.which("notify-send"):
        subprocess.run(["notify-send", title, text], check=False)


def run_plan(plan: dict, log) -> None:
    app_dir = Path(plan["app_dir"])
    log(f"{APP_NAME}: updating {plan['from_version']} -> {plan['version']} ({plan['kind']} install)")
    if not _wait_for_exit(int(plan.get("parent_pid", 0))):
        raise UpdateError("Leonida is still running - close it and try again")
    if plan["kind"] == "git":
        apply_git(plan["tag"], app_dir, log)
    else:
        log(f"Downloading {plan['zip_url']}")
        data = download_zip(plan["zip_url"])
        apply_zip(data, app_dir, DATA_DIR / "update-backup" / plan["from_version"], log)
    req = app_dir / "requirements.txt"
    if req.exists():
        _run([plan["python"], "-m", "pip", "install", "--disable-pip-version-check", "-r", str(req)], app_dir, log)
    log("Update finished.")


def helper_main(plan_path: str) -> int:
    log_dir = DATA_DIR / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logf = open(log_dir / f"update-{time.strftime('%Y%m%d-%H%M%S')}.log", "a", encoding="utf-8")

    def log(msg: str) -> None:
        print(msg, flush=True)
        logf.write(f"{time.strftime('%H:%M:%S')}  {msg}\n")
        logf.flush()

    plan = json.loads(Path(plan_path).read_text(encoding="utf-8"))
    ok = True
    try:
        run_plan(plan, log)
    except Exception as exc:  # noqa: BLE001 - report anything, then restart the old version
        ok = False
        log(f"UPDATE FAILED: {exc}")
        _message(f"The update to {plan.get('version')} did not complete:\n\n{exc}\n\n"
                 f"Leonida will start the version you had. Details: {log_dir}")
    finally:
        logf.close()
        try:
            Path(plan_path).unlink()
        except OSError:
            pass  # only a small leftover file; the next update writes its own
    app_dir = Path(plan["app_dir"])
    subprocess.Popen([plan["python"], str(app_dir / "app.py")], cwd=str(app_dir), close_fds=True,
                     creationflags=getattr(subprocess, "DETACHED_PROCESS", 0), start_new_session=os.name != "nt")
    if ok:
        time.sleep(1.5)  # let the user read "Update finished."
    return 0 if ok else 1


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--apply":
        sys.exit(helper_main(sys.argv[2]))
    beta = "--beta" in sys.argv[1:]
    rel = check_latest(include_beta=beta)
    if rel is None:
        print(f"{APP_NAME} {__version__}: no published release yet.")
    else:
        kind = "test build" if rel.prerelease else "release"
        print(f"{APP_NAME} {__version__}: latest {kind} {rel.version} "
              f"({'newer - update from the About box' if rel.newer else 'you are up to date'})")
