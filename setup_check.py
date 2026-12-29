"""Check my setup: what is missing before Leonida can play, and how to fix it, for people who are new to this.

``collect`` looks at the PC (on its own thread, some of it takes seconds), ``rows`` turns that into sentences. It only
looks: it plugs in no controller, presses nothing, installs nothing and calls no paid AI.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import capture
import viiper_pad

log = logging.getLogger(__name__)

GOOD, LOOK, BAD = "good", "look", "bad"  # green, yellow, red
UPDATE_CMD = "winget upgrade Alia5.VIIPER"
UINPUT_CMD = ("sudo modprobe uinput && echo uinput | sudo tee /etc/modules-load.d/uinput.conf && "
              "echo 'KERNEL==\"uinput\", MODE=\"0660\", GROUP=\"input\", OPTIONS+=\"static_node=uinput\"' | "
              "sudo tee /etc/udev/rules.d/60-leonida-uinput.rules && "
              "sudo udevadm control --reload-rules && sudo udevadm trigger && sudo usermod -aG input \"$USER\"")


@dataclass
class Row:
    key: str
    title: str
    level: str
    text: str
    command: str = ""  # to copy into a terminal


@dataclass
class Facts:
    """What was found. The first part comes from the window, the rest from ``collect``."""

    platform: str = sys.platform
    pad_type: str = "viiper:dualsense"
    pc_game: bool = False  # the game runs on this PC, not on a console
    card: bool = False  # the picture comes from a capture card
    titles: tuple[str, ...] = ()  # windows that may show the picture
    frame: np.ndarray | None = None
    capture_error: str = ""
    minimap: bool = False
    own_pad_plugged: bool = False  # Leonida's virtual controller is in
    copilot: bool = False
    copilot_pads: tuple[str, ...] = ()
    provider: str = "claude"
    provider_name: str = "Claude (Anthropic)"
    local_ai: bool = False
    base_url: str = ""
    # ---- collect
    viiper: str | None = None  # version of the running VIIPER, None: not running
    viiper_error: str = ""  # it answers, but not as it should
    viiper_exe: str = ""  # where it is installed
    driver_installed: bool = False
    driver_ready: bool = False
    uinput: bool = False
    linux_fix: tuple[str, str] = ("", "")  # what stands in VIIPER's way, the command against it
    window: str = ""  # title of the window with the picture
    client: str = ""  # title of the Remote Play app
    pads: tuple[str, ...] | None = None  # controllers on this PC; None: could not be read
    key: bool = False
    models: tuple[str, ...] | None = None  # of the local model server; None: it does not answer


# ------------------------------------------------------------------ looking
def installed_viiper() -> str:
    """Windows: the path of VIIPER's program, "" if it is not installed."""
    import winreg
    folder = Path(os.environ.get("LOCALAPPDATA", "")) / "VIIPER"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER,
                            r"Software\Microsoft\Windows\CurrentVersion\Uninstall\VIIPER") as k:
            folder = Path(winreg.QueryValueEx(k, "InstallLocation")[0])
    except OSError:
        pass  # installed by hand, or not at all
    exe = folder / "viiper.exe"
    return str(exe) if exe.is_file() else ""


def usbip_installed() -> bool:
    """Windows: usbip-win2, the driver that VIIPER needs, has been installed."""
    import winreg
    key = (r"Software\Microsoft\Windows\CurrentVersion\Uninstall"
           r"\{199505b0-b93d-4521-a8c7-897818e0205a}_is1")
    try:
        winreg.CloseKey(winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key, 0,
                                       winreg.KEY_READ | winreg.KEY_WOW64_64KEY))
        return True
    except OSError:
        return False


def usbip_ready() -> bool:
    """Windows: the driver runs. After the installation that can take a restart."""
    import ctypes
    import uuid
    guid = (ctypes.c_byte * 16).from_buffer_copy(uuid.UUID("B4030C06-DC5F-4FCC-87EB-E5515A0935C0").bytes_le)
    size = ctypes.c_ulong(0)
    failed = ctypes.WinDLL("cfgmgr32").CM_Get_Device_Interface_List_SizeW(ctypes.byref(size), ctypes.byref(guid),
                                                                          None, 0)  # 0: only those present now
    return not failed and size.value > 1  # 1: an empty list


def find_app(titles: Iterable[str]) -> str:
    """The title of the first window that has one of these texts in it. Leonida itself and browsers do not count: the
    download page of a Remote Play app has its name in the title too."""
    windows = capture.list_windows()
    for t in (t.strip().lower() for t in titles):
        for w in windows:
            if t and t in w.title.lower():
                pid, program = capture._plat.window_process(w.hwnd)
                if pid != os.getpid() and program not in capture.NOT_GAMES - {"steam", "steamwebhelper", "vlc", "obs",
                                                                              "obs64"}:
                    return w.title
    return ""


def controllers() -> tuple[str, ...]:
    from copilot import SdlPadReader
    reader = SdlPadReader()
    try:
        return tuple(p.name for p in reader.pads())
    finally:
        reader.shutdown()


def collect(f: Facts) -> Facts:
    """Fill in what has to be looked up. Whatever fails counts as not there."""
    def ask(what, otherwise):
        try:
            return what()
        except Exception as exc:  # noqa: BLE001 - one row must not take the others with it
            log.info("Check my setup: %s", exc)
            return otherwise

    if f.pad_type.startswith("viiper:"):
        try:
            f.viiper = viiper_pad.version() or "?"
        except viiper_pad.ViiperError as exc:
            if "is not running" not in str(exc):
                f.viiper_error = str(exc)
        if f.platform == "win32":
            f.viiper_exe = ask(installed_viiper, "")
            f.driver_installed = ask(usbip_installed, False)
            f.driver_ready = ask(usbip_ready, False)
        elif f.viiper is not None:
            f.linux_fix = ask(viiper_pad.attach_problem, ("", ""))
    elif f.platform != "win32":
        f.uinput = os.access("/dev/uinput", os.W_OK)
    if not f.card:
        f.window = ask(lambda: find_app(f.titles), "")
    if not f.pc_game:
        f.client = ask(lambda: find_app(capture.INPUT_CLIENT_TITLES), "")
    f.pads = f.copilot_pads if f.copilot else ask(controllers, None)
    if f.local_ai:
        from local_ai import list_local_models
        models = ask(lambda: list_local_models(f.base_url, f.provider, timeout=3.0), None)
        f.models = None if models is None else tuple(models)
    else:
        import secrets_store
        f.key = ask(lambda: secrets_store.resolve_key(f.provider) is not None, False)
    return f


# ------------------------------------------------------------------ telling
def _old(version: str) -> bool:
    try:
        return tuple(int(x) for x in version.lstrip("v").split("-")[0].split(".")[:2]) < (0, 10)
    except ValueError:
        return False


def pad_row(f: Facts) -> Row:
    def row(level: str, text: str, command: str = "") -> Row:
        return Row("pad", "Leonida's controller", level, text, command)

    if not f.pad_type.startswith("viiper:"):
        if f.platform == "win32":
            return row(LOOK, "You chose the older ViGEmBus controller. It still works, but is no longer developed. If the "
                             "test below does nothing, choose a VIIPER one in the Controls tab and check again.")
        if f.uinput:
            return row(GOOD, "Linux lets Leonida create its controller.")
        return row(BAD, "Linux does not let Leonida create a controller yet. Run this in a terminal, then log out and "
                        "in again.", UINPUT_CMD)
    if f.viiper_error:
        return row(BAD, f"VIIPER does not answer as it should. Quit it, start it again and check again. ({f.viiper_error})")
    if f.platform != "win32":
        if f.viiper is None:
            return row(BAD, "VIIPER is not running. If it is installed, start it with: "
                            f"{viiper_pad.LINUX_START_CMD}. If not, this installs it.", viiper_pad.LINUX_INSTALL_CMD)
        text, command = f.linux_fix
        if text:
            return row(BAD, text, command)
        return row(GOOD, f"VIIPER {f.viiper} is running.")
    if f.viiper is None and not f.viiper_exe:
        return row(BAD, "VIIPER, the free program that makes Leonida's controller, is not installed. Click the Windows "
                        "Start button, type \"powershell\" and press Enter. Press Copy here, paste it there with Ctrl+V "
                        "and press Enter. Afterwards restart Windows.", viiper_pad.INSTALL_CMD)
    if not f.driver_ready:
        if f.driver_installed:
            return row(BAD, "Restart Windows: the driver that VIIPER needs is installed, but does not run yet.")
        return row(BAD, "VIIPER is there, but the driver it needs is missing. Paste this in PowerShell, say yes when "
                        "Windows asks, then restart Windows.",
                   f"& \"{f.viiper_exe}\" install" if f.viiper_exe else f"{viiper_pad.INSTALL_CMD} --force")
    if f.viiper is None:
        return row(BAD, "VIIPER is installed, but not running. Click the Windows Start button, type \"viiper\" and press "
                        "Enter. Its icon then appears near the clock.")
    if _old(f.viiper):
        return row(LOOK, f"VIIPER {f.viiper} is running, but it is old. Update it in PowerShell.", UPDATE_CMD)
    return row(GOOD, f"VIIPER {f.viiper} is running, and its driver too.")


def client_row(f: Facts) -> Row | None:
    """The way of Leonida's buttons to the console."""
    if f.pc_game:
        return None
    if f.client:
        return Row("client", "Way to the console", GOOD, f"\"{f.client}\" is open. It must be connected to your console.")
    app = "PS Remote Play" if f.platform == "win32" else "chiaki-ng"
    return Row("client", "Way to the console", BAD, f"No Remote Play app is open. Install {app}, a free app, open it and "
               "connect it to your PlayStation." + (" The capture card only brings the picture; Leonida's buttons need "
                                                    "this app." if f.card else ""))


def picture_row(f: Facts) -> Row:
    def row(level: str, text: str) -> Row:
        return Row("picture", "Picture of the game", level, text)

    if f.frame is None:
        if f.card:
            return row(BAD, f"No picture from the capture card. {f.capture_error or 'Is it connected?'} Close other "
                            "programs that use the card, such as Elgato Studio.")
        if f.window:
            return row(BAD, f"\"{f.window}\" is open, but gives no picture. Open its window: it must not be minimised.")
        return row(BAD, "The game's window was not found. Start the game, in a window or borderless." if f.pc_game else
                   "No window with the console's picture was found. Open the Remote Play app and connect it. If you use a "
                   "capture card, choose it in the Capture tab.")
    if int(f.frame[::16, ::16].max()) <= 16:
        return row(BAD, "The picture is black. Is the console on and the game started? With a capture card, turn HDCP off "
                        "(PS5: Settings, System, HDMI).")
    if not f.card and not f.window:
        return row(LOOK, "There is a picture, but it seems to come from a browser or another program. Open the game's own "
                         "window, or look at the Capture tab.")
    return row(GOOD, "The picture arrives" + (f" from \"{f.window}\"." if f.window else " from the capture card."))


def minimap_row(f: Facts) -> Row:
    if f.minimap:
        return Row("minimap", "Minimap", GOOD, "Leonida sees the minimap.")
    return Row("minimap", "Minimap", LOOK, "No minimap in the picture. That is normal in menus and when no game is running. "
               "In the game, the red corners must sit around the minimap; if they don't, use Calibrate in the Capture tab.")


def pads_row(f: Facts) -> Row:
    def row(level: str, text: str) -> Row:
        return Row("pads", "Your own controller", level, text)

    if f.pads is None:
        return row(LOOK, "Leonida could not look for other controllers. Turn yours off before you start.")
    if f.copilot:
        return row(GOOD, "Co-pilot is on: Leonida passes your controller on" + (f" ({f.pads[0]})." if f.pads else
                                                                                 " as soon as it is connected."))
    others = len(f.pads) - f.own_pad_plugged
    if others > 0:
        return row(LOOK, f"A controller is connected to this PC ({f.pads[0]}). It would be player 1, and the game would "
                         "ignore Leonida. Turn it off before the test: hold its PS button for 10 seconds, or unplug it.")
    return row(GOOD, "No other controller on this PC." + ("" if f.pc_game else " If one is connected to the console itself, "
                                                          "turn it off too; Leonida cannot see that from here."))


def ai_row(f: Facts) -> Row:
    def row(level: str, text: str) -> Row:
        return Row("ai", "AI", level, text)

    without = "Without an AI, Leonida shows the picture and tests the controller, but it does not play."
    if f.local_ai:
        if f.models is None:
            return row(LOOK, f"{f.provider_name} does not answer. Start that program. {without}")
        if not f.models:
            return row(LOOK, f"{f.provider_name} is running, but has no model yet. Download one there that can see pictures. "
                             f"{without}")
        return row(GOOD, f"{f.provider_name} is running. It is free.")
    if f.key:
        return row(GOOD, f"A key for {f.provider_name} is saved. The provider charges you while Leonida plays; the AI tab "
                         "has a limit.")
    if f.provider == "custom" and f.base_url:
        return row(LOOK, "Your own server is set, without a key. Test it in the AI tab.")
    return row(LOOK, f"No key for {f.provider_name} is saved. {without} To let it play, paste a key in the AI tab (the "
                     "provider charges you) or choose a local model there (free, needs a strong PC).")


def rows(f: Facts) -> list[Row]:
    return [r for r in (pad_row(f), client_row(f), picture_row(f), minimap_row(f), pads_row(f), ai_row(f)) if r]


def ready(rs: Iterable[Row]) -> bool:
    """Good enough for the controller test: the game needs neither an AI nor a minimap for that."""
    return all(r.level != BAD for r in rs)


# ------------------------------------------------------------------ the first start
def note_first_start(settings) -> None:
    """Call it before anything else is saved. Somebody who used Leonida before has settings."""
    if not settings.allKeys():
        settings.setValue("setup_check", "due")


def first_start(settings) -> bool:
    """True once: show the check."""
    if settings.value("setup_check", "") != "due":
        return False
    settings.setValue("setup_check", "shown")
    return True
