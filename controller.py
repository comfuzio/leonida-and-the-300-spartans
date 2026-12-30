"""Virtual controller with guaranteed-safe release. Two drivers:

* vgamepad (uinput on Linux; on Windows the archived ViGEmBus driver, kept for people who already use it):
  Xbox 360 or DualShock 4 - ``pad_type`` "xbox"/"ds4";
* VIIPER (USB/IP, see viiper_pad.py): Xbox 360, DualShock 4 or DualSense - ``pad_type``
  "viiper:xbox" / "viiper:ds4" / "viiper:dualsense".

The rest of the app always uses Xbox button names; the DualShock 4 backend translates them
(A=Cross, B=Circle, X=Square, Y=Triangle, BACK=Touchpad, START=Options). PS Remote Play only
accepts PlayStation controllers, so the PlayStation profile uses ``pad_type="viiper:dualsense"`` on Windows.

All public methods are thread-safe. Timed button presses are non-blocking: call
``tick()`` from the control loop and expired presses are released there.
If ViGEmBus is not available the controller runs in *dry-run* mode so the rest
of the app (capture, vision, planner, GUI) can still be tested.
"""

from __future__ import annotations

import atexit
import logging
import os
import sys
import threading
import time
from dataclasses import dataclass, field

log = logging.getLogger(__name__)

try:  # vgamepad raises at import/instantiation if ViGEmBus is missing
    import vgamepad as vg

    _VG_IMPORT_ERROR: Exception | None = None
except Exception as exc:  # pragma: no cover - depends on the host
    vg = None
    _VG_IMPORT_ERROR = exc


# Logical button names used by the rest of the app -> XUSB button attribute.
# Through PS Remote Play an Xbox pad maps A=Cross, B=Circle, X=Square, Y=Triangle,
# BACK(View)=Touchpad, START(Menu)=Options.
BUTTONS: dict[str, str] = {
    "A": "XUSB_GAMEPAD_A",
    "B": "XUSB_GAMEPAD_B",
    "X": "XUSB_GAMEPAD_X",
    "Y": "XUSB_GAMEPAD_Y",
    "LB": "XUSB_GAMEPAD_LEFT_SHOULDER",
    "RB": "XUSB_GAMEPAD_RIGHT_SHOULDER",
    "L3": "XUSB_GAMEPAD_LEFT_THUMB",
    "R3": "XUSB_GAMEPAD_RIGHT_THUMB",
    "BACK": "XUSB_GAMEPAD_BACK",
    "START": "XUSB_GAMEPAD_START",
    "DPAD_UP": "XUSB_GAMEPAD_DPAD_UP",
    "DPAD_DOWN": "XUSB_GAMEPAD_DPAD_DOWN",
    "DPAD_LEFT": "XUSB_GAMEPAD_DPAD_LEFT",
    "DPAD_RIGHT": "XUSB_GAMEPAD_DPAD_RIGHT",
}


PAD_TYPES = ("xbox", "ds4", "viiper:xbox", "viiper:ds4", "viiper:dualsense")
_VG_DRIVER = "ViGEmBus" if sys.platform == "win32" else "uinput"
PAD_LABELS = {"xbox": f"Xbox 360 ({_VG_DRIVER})", "ds4": f"DualShock 4 ({_VG_DRIVER})", "viiper:xbox": "Xbox 360 (VIIPER)",
              "viiper:ds4": "DualShock 4 (VIIPER)", "viiper:dualsense": "DualSense (VIIPER)"}

def pad_choices(platform: str | None = None) -> list[tuple[str, str]]:
    """(label, pad_type) for the Controls tab, the recommended ones first."""
    win = (platform or sys.platform) == "win32"
    viiper = [("DualSense  ·  VIIPER  ·  " + ("PS Remote Play / Asobi" if win else "chiaki-ng"), "viiper:dualsense"),
              ("Xbox 360  ·  VIIPER  ·  PC game / chiaki-ng", "viiper:xbox"),
              ("DualShock 4  ·  VIIPER", "viiper:ds4")]
    if win:
        return viiper + [("DualShock 4  ·  ViGEmBus (older driver)", "ds4"),
                         ("Xbox 360  ·  ViGEmBus (older driver)", "xbox")]
    return [("Xbox 360  ·  uinput  ·  chiaki-ng / PC game", "xbox"), ("DualShock 4  ·  uinput", "ds4")] + viiper


# Logical name -> DS4_BUTTONS member (BACK and the D-pad are handled separately).
DS4_MAP: dict[str, str] = {
    "A": "DS4_BUTTON_CROSS", "B": "DS4_BUTTON_CIRCLE", "X": "DS4_BUTTON_SQUARE",
    "Y": "DS4_BUTTON_TRIANGLE", "LB": "DS4_BUTTON_SHOULDER_LEFT", "RB": "DS4_BUTTON_SHOULDER_RIGHT",
    "L3": "DS4_BUTTON_THUMB_LEFT", "R3": "DS4_BUTTON_THUMB_RIGHT", "START": "DS4_BUTTON_OPTIONS",
}
_DS4_DPAD = {  # (up, down, left, right) -> DS4_DPAD_DIRECTIONS member
    (1, 0, 0, 0): "NORTH", (0, 1, 0, 0): "SOUTH", (0, 0, 1, 0): "WEST", (0, 0, 0, 1): "EAST",
    (1, 0, 1, 0): "NORTHWEST", (1, 0, 0, 1): "NORTHEAST", (0, 1, 1, 0): "SOUTHWEST", (0, 1, 0, 1): "SOUTHEAST",
}


def _ds4_dpad(buttons: set[str]) -> str:
    key = tuple(int(f"DPAD_{d}" in buttons) for d in ("UP", "DOWN", "LEFT", "RIGHT"))
    return "DS4_BUTTON_DPAD_" + _DS4_DPAD.get(key, "NONE")


RETRY_S, RETRY_MAX_S = 0.5, 2.0  # pause between attempts when the driver fails


def _clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return lo if v < lo else hi if v > hi else float(v)


@dataclass
class PadState:
    lx: float = 0.0
    ly: float = 0.0
    rx: float = 0.0
    ry: float = 0.0
    lt: float = 0.0
    rt: float = 0.0
    buttons: set[str] = field(default_factory=set)

    def copy(self) -> "PadState":
        return PadState(self.lx, self.ly, self.rx, self.ry, self.lt, self.rt, set(self.buttons))


def driver_hint(error: str | None, platform: str | None = None) -> str:
    """What to do when the virtual pad could not be created, in plain words ('' when there is no error
    or it was a requested dry run)."""
    if not error or error == "Dry-run requested":
        return ""
    if error.startswith("VIIPER"):
        from viiper_pad import attach_hint, install_hint
        hint = install_hint(platform)
        if "auto-attach" in error and (platform or sys.platform).startswith("linux"):
            hint = attach_hint()
        return error if hint in error else f"{error}. {hint}"
    if (platform or sys.platform) == "win32":
        return ("The ViGEmBus driver is not installed or not running, so Leonida cannot plug in a virtual "
                "controller and no button reaches the game. ViGEmBus is no longer developed: better install VIIPER "
                "in a terminal with 'winget install Alia5.VIIPER', restart Windows, start VIIPER and pick a VIIPER "
                "controller in the Controls tab. To stay with ViGEmBus: 'winget install --id ViGEm.ViGEmBus', "
                "then restart Leonida.")
    return ("Leonida cannot create a virtual controller: load the uinput module and allow your user to "
            "write /dev/uinput (see the README's Linux section), then restart Leonida.")


class Controller:
    """Thread-safe wrapper around a virtual Xbox 360 or DualShock 4 pad."""

    def __init__(self, dry_run: bool = False, pad_type: str = "xbox") -> None:
        """``dry_run=True`` (or env LEONIDA_DRY_RUN=1) never plugs in a virtual pad at all."""
        if pad_type not in PAD_TYPES:
            raise ValueError(f"pad_type must be one of {PAD_TYPES}")
        self.pad_type = pad_type
        self._lock = threading.RLock()
        self._state = PadState()
        self._release_at: dict[str, float] = {}
        self._pad = None
        self.dry_run = True
        self.error: str | None = None
        self._viiper = None  # ViiperPad when pad_type is "viiper:..."
        self.blocked: frozenset[str] = frozenset()  # Leonida may not press these now, whichever part of it wants to
        self.lost = False  # the driver stopped taking input: nothing reaches the game
        self._lost_t = float("-inf")
        self._retry_s = RETRY_S
        self._closed = threading.Event()
        if dry_run or os.environ.get("LEONIDA_DRY_RUN", "").strip() not in ("", "0"):
            self.error = "Dry-run requested"
        elif pad_type.startswith("viiper:"):
            from viiper_pad import ViiperError, ViiperPad
            try:
                self._viiper = ViiperPad(pad_type.split(":", 1)[1])
                self.dry_run = False
            except ViiperError as exc:
                msg = str(exc)
                self.error = msg if msg.startswith("VIIPER") else f"VIIPER unavailable: {msg}"
        elif vg is None:
            self.error = f"vgamepad unavailable: {_VG_IMPORT_ERROR}"
        else:
            try:
                self._pad = vg.VDS4Gamepad() if pad_type == "ds4" else vg.VX360Gamepad()
                self.dry_run = False
            except Exception as exc:  # ViGEmBus driver missing / not running, or no /dev/uinput access
                self.error = (f"ViGEmBus not reachable: {exc}" if sys.platform == "win32" else
                              f"Cannot create a virtual gamepad ({exc}). Load uinput and allow your user to "
                              "write /dev/uinput - see the README's Linux section.")
        self.hint = "" if dry_run else driver_hint(self.error)
        if self.error:
            log.warning("%s - controller running in DRY-RUN mode", self.error)
        atexit.register(self.release_all)

    @property
    def missing_driver(self) -> bool:
        """True when a live pad was wanted but the virtual-pad driver could not be reached."""
        return bool(self.hint)

    # ---------------------------------------------------------------- state
    @property
    def rumble(self):
        """The vibration the game sends (viiper_pad.Rumble); None when the controller cannot tell."""
        return self._viiper.rumble if self._viiper is not None else None

    @property
    def state(self) -> PadState:
        with self._lock:
            return self._state.copy()

    def _push(self) -> None:
        """Send the current state to the driver. Caller holds the lock. Never raises: while the driver does not
        answer, ``lost`` is True and ``_retry`` sends the state of that moment as soon as it can."""
        self._state.buttons -= self.blocked
        if self._viiper is not None:
            try:
                self._viiper.send(self._state)
            except Exception as exc:  # VIIPER quit: stop sending, keep the app running
                log.error("%s - no more controller input will be sent", exc)
                self.error = f"VIIPER connection lost: {exc}"
                self.lost = True
                viiper, self._viiper = self._viiper, None
                # Unplugging lets go of whatever was pressed last. It may wait for VIIPER, so not here.
                self._beside(viiper.close, "ViiperUnplug")
            return
        if self._pad is None or self.lost:
            return
        try:
            self._send()
        except Exception as exc:  # the driver fails: the last state it took may still be pressed
            now = time.monotonic()
            if now - self._lost_t > 60.0:
                self._retry_s = RETRY_S
            self.lost, self._lost_t = True, now
            self.error = f"Virtual controller lost: {exc}"
            log.error("%s - trying again until it answers", self.error)
            self._beside(self._retry, "PadRetry")

    @staticmethod
    def _beside(what, name: str) -> None:
        try:
            threading.Thread(target=what, name=name, daemon=True).start()
        except RuntimeError as exc:  # Leonida is closing: Windows unplugs the controller then
            log.debug("%s not started: %s", name, exc)

    def _retry(self) -> None:
        """Runs only while the driver fails, also after Stop: what was pressed must still be let go."""
        while not self._closed.wait(self._retry_s):
            self._retry_s = min(RETRY_MAX_S, 2 * self._retry_s)
            with self._lock:
                if self._pad is None:
                    return
                try:
                    self._send()
                except Exception:  # noqa: BLE001 - still gone; it was logged when it began
                    continue
                self.lost, self.error = False, None
                log.warning("The virtual controller answers again.")
                return

    def _send(self) -> None:
        """The current state for vgamepad's driver. Caller holds the lock."""
        s = self._state
        if self.pad_type == "ds4":
            self._push_ds4(s)
            return
        self._pad.left_joystick_float(x_value_float=s.lx, y_value_float=s.ly)
        self._pad.right_joystick_float(x_value_float=s.rx, y_value_float=s.ry)
        self._pad.left_trigger_float(value_float=s.lt)
        self._pad.right_trigger_float(value_float=s.rt)
        for name, attr in BUTTONS.items():
            btn = getattr(vg.XUSB_BUTTON, attr)
            if name in s.buttons:
                self._pad.press_button(button=btn)
            else:
                self._pad.release_button(button=btn)
        self._pad.update()

    def _push_ds4(self, s: PadState) -> None:
        pad = self._pad
        # DS4 sticks: Y grows downward, so flip to keep "positive = up" everywhere in the app.
        pad.left_joystick_float(x_value_float=s.lx, y_value_float=-s.ly)
        pad.right_joystick_float(x_value_float=s.rx, y_value_float=-s.ry)
        pad.left_trigger_float(value_float=s.lt)
        pad.right_trigger_float(value_float=s.rt)
        digital = {**DS4_MAP, "_LT": "DS4_BUTTON_TRIGGER_LEFT", "_RT": "DS4_BUTTON_TRIGGER_RIGHT"}
        pressed = set(s.buttons) | ({"_LT"} if s.lt > 0.05 else set()) | ({"_RT"} if s.rt > 0.05 else set())
        for name, member in digital.items():
            btn = getattr(vg.DS4_BUTTONS, member)
            (pad.press_button if name in pressed else pad.release_button)(button=btn)
        touch = vg.DS4_SPECIAL_BUTTONS.DS4_SPECIAL_BUTTON_TOUCHPAD
        (pad.press_special_button if "BACK" in s.buttons else pad.release_special_button)(special_button=touch)
        pad.directional_pad(direction=getattr(vg.DS4_DPAD_DIRECTIONS, _ds4_dpad(s.buttons)))
        pad.update()

    def set_state(self, state: PadState) -> None:
        """Replace the whole pad state at once (co-pilot passthrough of the player's own controller).
        What Leonida may not press now, the player still may."""
        with self._lock:
            self._state = PadState(_clamp(state.lx), _clamp(state.ly), _clamp(state.rx), _clamp(state.ry),
                                   _clamp(state.lt, 0.0), _clamp(state.rt, 0.0),
                                   {b for b in state.buttons if b in BUTTONS})
            self._release_at.clear()
            blocked, self.blocked = self.blocked, frozenset()
            try:
                self._push()
            finally:
                self.blocked = blocked

    # ------------------------------------------------------------- analogue
    def set_axes(
        self,
        *,
        lx: float | None = None,
        ly: float | None = None,
        rx: float | None = None,
        ry: float | None = None,
        lt: float | None = None,
        rt: float | None = None,
    ) -> None:
        with self._lock:
            s = self._state
            if lx is not None:
                s.lx = _clamp(lx)
            if ly is not None:
                s.ly = _clamp(ly)
            if rx is not None:
                s.rx = _clamp(rx)
            if ry is not None:
                s.ry = _clamp(ry)
            if lt is not None:
                s.lt = _clamp(lt, 0.0, 1.0)
            if rt is not None:
                s.rt = _clamp(rt, 0.0, 1.0)
            self._push()

    # -------------------------------------------------------------- buttons
    def block(self, *names: str) -> None:
        """Send none of these from now on, and let go of them; without names everything is allowed again."""
        with self._lock:
            self.blocked = frozenset(names)
            self._push()

    def hold(self, name: str) -> None:
        self._check(name)
        with self._lock:
            self._state.buttons.add(name)
            self._release_at.pop(name, None)
            self._push()

    def release(self, name: str) -> None:
        with self._lock:
            self._state.buttons.discard(name)
            self._release_at.pop(name, None)
            self._push()

    def tap(self, name: str, duration: float = 0.12) -> None:
        """Press now; released by ``tick()`` after ``duration`` seconds."""
        self._check(name)
        with self._lock:
            self._state.buttons.add(name)
            self._release_at[name] = time.monotonic() + max(0.03, duration)
            self._push()

    def tick(self) -> None:
        """Release timed presses whose time is up. Call every loop iteration."""
        now = time.monotonic()
        with self._lock:
            due = [b for b, t in self._release_at.items() if t <= now]
            if not due:
                return
            for b in due:
                self._state.buttons.discard(b)
                del self._release_at[b]
            self._push()

    # ---------------------------------------------------------------- safety
    def release_all(self) -> None:
        """Zero every axis, trigger and button. Never raises."""
        with self._lock:
            self._state = PadState()
            self._release_at.clear()
            self._push()

    def close(self) -> None:
        self.release_all()
        self._closed.set()
        atexit.unregister(self.release_all)  # else every closed controller is kept until the program ends
        with self._lock:
            self._pad = None  # vgamepad unplugs the device on garbage collection
            viiper, self._viiper = self._viiper, None
        if viiper is not None:
            viiper.close()

    def __enter__(self) -> "Controller":
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @staticmethod
    def _check(name: str) -> None:
        if name not in BUTTONS:
            raise ValueError(f"Unknown button {name!r}; expected one of {sorted(BUTTONS)}")
