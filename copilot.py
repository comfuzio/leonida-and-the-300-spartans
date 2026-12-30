"""Co-pilot: your own controller, passed through Leonida's virtual pad.

The console then sees ONE controller (Leonida's virtual one, always player 1). Leonida reads your
physical controller in the background with SDL and:

* while you don't touch it, the AI drives;
* the moment you move a stick or press a button, your input goes straight through and the AI pauses
  ("you have the controller");
* after ``idle_s`` seconds without input - or at once when you hold L3+R3 for a second - control goes
  back to the AI, which looks at the screen again (you may have set a new waypoint).

Your physical controller must be hidden from the Remote Play app (HidHide on Windows, with Leonida
on its allow-list), or the console sees two controllers again.

``CopilotMixer`` is the handover logic (pure, tested); ``SdlPadReader`` reads the controller (all SDL
calls stay on the co-pilot thread); ``Copilot`` runs both and writes to the Controller.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass

from controller import PadState

log = logging.getLogger(__name__)

STICK_ACTIVE = 0.25  # stick deflection that counts as "the player is steering"
TRIGGER_ACTIVE = 0.10
HANDBACK_HOLD_S = 1.0  # hold L3+R3 this long to give control back at once
POLL_HZ = 250


def is_active(s: PadState) -> bool:
    return (bool(s.buttons) or s.lt > TRIGGER_ACTIVE or s.rt > TRIGGER_ACTIVE
            or max(abs(s.lx), abs(s.ly), abs(s.rx), abs(s.ry)) > STICK_ACTIVE)


@dataclass
class MixOut:
    forward: PadState | None  # state to write to the virtual pad now, or None to leave it to the AI
    changed: str = ""  # "" / "player" (player took over) / "ai" (control handed back)


class CopilotMixer:
    """Decides who drives. Feed it the physical pad state every poll."""

    def __init__(self, idle_s: float = 5.0) -> None:
        self.idle_s = idle_s
        self.player_has_control = False
        self._last_active = 0.0
        self._combo_since: float | None = None
        self._suppress_until_release = False

    def step(self, now: float, state: PadState | None) -> MixOut:
        if state is None:  # controller unplugged: give control back right away
            if self.player_has_control:
                self.player_has_control = False
                return MixOut(PadState(), "ai")
            return MixOut(None)
        combo = "L3" in state.buttons and "R3" in state.buttons
        if combo:
            self._combo_since = self._combo_since if self._combo_since is not None else now
            if self.player_has_control and now - self._combo_since >= HANDBACK_HOLD_S:
                self.player_has_control = False
                self._suppress_until_release = True
                return MixOut(PadState(), "ai")
        else:
            self._combo_since = None
        if self._suppress_until_release:  # ignore the handback combo itself until it is let go
            if is_active(state):
                return MixOut(None)
            self._suppress_until_release = False
        if is_active(state):
            self._last_active = now
            if not self.player_has_control:
                self.player_has_control = True
                return MixOut(state, "player")
            return MixOut(state)
        if self.player_has_control:
            if now - self._last_active >= self.idle_s:
                self.player_has_control = False
                return MixOut(PadState(), "ai")
            return MixOut(state)  # resting thumbs: still the player's turn, sticks centred
        return MixOut(None)


@dataclass(frozen=True)
class PadInfo:
    instance_id: int
    name: str


class SdlPadReader:
    """Physical controllers through SDL2 (PySDL2 + pysdl2-dll). Create and use on ONE thread."""

    def __init__(self) -> None:
        import warnings
        with warnings.catch_warnings():  # "Using SDL2 binaries from pysdl2-dll" is expected
            warnings.simplefilter("ignore")
            import sdl2  # raises ImportError when SDL is missing
        self.sdl = sdl2
        sdl2.SDL_SetHint(b"SDL_JOYSTICK_ALLOW_BACKGROUND_EVENTS", b"1")  # read it while Asobi has focus
        # Only READ controllers. SDL would otherwise write to every PlayStation pad it sees - lights,
        # player LEDs, rumble mode - including Leonida's own virtual DualSense and the one DSX manages.
        for hint in (b"SDL_JOYSTICK_HIDAPI_PS5_RUMBLE", b"SDL_JOYSTICK_HIDAPI_PS4_RUMBLE",
                     b"SDL_JOYSTICK_HIDAPI_PS5_PLAYER_LED"):
            sdl2.SDL_SetHint(hint, b"0")
        if sdl2.SDL_Init(sdl2.SDL_INIT_GAMECONTROLLER) != 0:
            raise RuntimeError(f"SDL could not start: {sdl2.SDL_GetError().decode(errors='replace')}")
        self._ctrl = None
        self.opened: PadInfo | None = None
        s = sdl2
        self._buttons = {
            s.SDL_CONTROLLER_BUTTON_A: "A", s.SDL_CONTROLLER_BUTTON_B: "B", s.SDL_CONTROLLER_BUTTON_X: "X",
            s.SDL_CONTROLLER_BUTTON_Y: "Y", s.SDL_CONTROLLER_BUTTON_LEFTSHOULDER: "LB",
            s.SDL_CONTROLLER_BUTTON_RIGHTSHOULDER: "RB", s.SDL_CONTROLLER_BUTTON_LEFTSTICK: "L3",
            s.SDL_CONTROLLER_BUTTON_RIGHTSTICK: "R3", s.SDL_CONTROLLER_BUTTON_START: "START",
            s.SDL_CONTROLLER_BUTTON_TOUCHPAD: "BACK",  # Leonida's BACK is the PlayStation touchpad
            s.SDL_CONTROLLER_BUTTON_DPAD_UP: "DPAD_UP", s.SDL_CONTROLLER_BUTTON_DPAD_DOWN: "DPAD_DOWN",
            s.SDL_CONTROLLER_BUTTON_DPAD_LEFT: "DPAD_LEFT", s.SDL_CONTROLLER_BUTTON_DPAD_RIGHT: "DPAD_RIGHT",
        }

    def pads(self) -> list[PadInfo]:
        s = self.sdl
        s.SDL_PumpEvents()
        out = []
        for i in range(s.SDL_NumJoysticks()):
            if s.SDL_IsGameController(i):
                name = (s.SDL_GameControllerNameForIndex(i) or b"Controller").decode(errors="replace")
                out.append(PadInfo(int(s.SDL_JoystickGetDeviceInstanceID(i)), name))
        return out

    def open(self, instance_id: int) -> bool:
        s = self.sdl
        self.close()
        for i in range(s.SDL_NumJoysticks()):
            if s.SDL_IsGameController(i) and int(s.SDL_JoystickGetDeviceInstanceID(i)) == instance_id:
                ctrl = s.SDL_GameControllerOpen(i)
                if ctrl:
                    self._ctrl = ctrl
                    name = (s.SDL_GameControllerName(ctrl) or b"Controller").decode(errors="replace")
                    self.opened = PadInfo(instance_id, name)
                    return True
        return False

    def read(self) -> PadState | None:
        """Current state, or None when no controller is open or it was unplugged."""
        s = self.sdl
        if self._ctrl is None:
            return None
        s.SDL_GameControllerUpdate()
        if not s.SDL_GameControllerGetAttached(self._ctrl):
            self.close()
            return None

        def axis(a) -> float:
            return max(-1.0, s.SDL_GameControllerGetAxis(self._ctrl, a) / 32767.0)

        buttons = {name for b, name in self._buttons.items() if s.SDL_GameControllerGetButton(self._ctrl, b)}
        return PadState(lx=axis(s.SDL_CONTROLLER_AXIS_LEFTX), ly=-axis(s.SDL_CONTROLLER_AXIS_LEFTY),
                        rx=axis(s.SDL_CONTROLLER_AXIS_RIGHTX), ry=-axis(s.SDL_CONTROLLER_AXIS_RIGHTY),
                        lt=max(0.0, axis(s.SDL_CONTROLLER_AXIS_TRIGGERLEFT)),
                        rt=max(0.0, axis(s.SDL_CONTROLLER_AXIS_TRIGGERRIGHT)), buttons=buttons)

    def close(self) -> None:
        if self._ctrl is not None:
            self.sdl.SDL_GameControllerClose(self._ctrl)
        self._ctrl, self.opened = None, None

    def shutdown(self) -> None:
        self.close()
        self.sdl.SDL_QuitSubSystem(self.sdl.SDL_INIT_GAMECONTROLLER)


class Copilot:
    """Background thread: reads the chosen physical controller and, when the player has control, writes
    it to the virtual pad. ``pad_getter`` returns the live Controller (or None); ``on_change(who)`` is
    called with "player" / "ai" on handover (from this thread)."""

    def __init__(self, pad_getter: Callable[[], object], on_change: Callable[[str], None] = lambda who: None,
                 log_fn: Callable[[str], None] = lambda m: None, prefer_name: str = "", idle_s: float = 5.0,
                 reader_factory: Callable[[], object] = SdlPadReader) -> None:
        self.pad_getter, self.on_change, self.log = pad_getter, on_change, log_fn
        self.prefer_name = prefer_name
        self.mixer = CopilotMixer(idle_s)
        self._reader_factory = reader_factory
        self._virtual_ids: set[int] = set()
        self._known_ids: set[int] = set()
        self._watch_until = 0.0
        self.pads: list[PadInfo] = []  # physical controllers seen (Leonida's own virtual pads left out)
        self.opened: PadInfo | None = None
        self.error = ""
        self._reopen = False
        self.ready = threading.Event()  # it knows which controllers were there before Leonida's own
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- control
    @property
    def player_has_control(self) -> bool:
        return self.mixer.player_has_control

    def start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="Copilot", daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    def use(self, name: str) -> None:
        """Read the controller with this name from now on."""
        self.prefer_name = name
        self._reopen = True

    def expect_virtual_pad(self, seconds: float = 6.0) -> None:
        """Leonida is about to plug in its virtual pad: any controller that appears in the next few
        seconds is ours, so never read it (that would loop the AI's input back to itself)."""
        self._watch_until = time.monotonic() + seconds

    # ---------------------------------------------------------------- thread
    def _run(self) -> None:
        try:
            reader = self._reader_factory()
        except Exception as exc:  # noqa: BLE001 - SDL missing: co-pilot unavailable, the rest works
            self.error = f"Co-pilot unavailable: cannot read controllers ({exc})"
            self.log(self.error)
            return
        self._known_ids = {p.instance_id for p in reader.pads()}
        self.ready.set()
        last_scan = 0.0
        try:
            while not self._stop.is_set():
                now = time.monotonic()
                if now - last_scan > 0.5:
                    last_scan = now
                    self._scan(reader, now)
                state = reader.read()
                if state is None and reader.opened is None:
                    self.opened = None
                out = self.mixer.step(now, state)
                if out.changed:
                    self._announce(out.changed)
                if out.forward is not None:
                    pad = self.pad_getter()
                    if pad is not None and not getattr(pad, "dry_run", True):
                        pad.set_state(out.forward)
                self._stop.wait(1.0 / POLL_HZ)
        finally:
            if self.mixer.player_has_control:  # else the last buttons stay pressed and the AI waits for ever
                self.mixer.player_has_control = False
                pad = self.pad_getter()
                if pad is not None:
                    pad.set_state(PadState())
            reader.shutdown()

    def _scan(self, reader, now: float) -> None:
        pads = reader.pads()
        ids = {p.instance_id for p in pads}
        new = ids - self._known_ids
        if new and now < self._watch_until:
            self._virtual_ids |= new
        self._known_ids = ids
        self._virtual_ids &= ids
        self.pads = [p for p in pads if p.instance_id not in self._virtual_ids]
        if reader.opened is not None and (reader.opened.instance_id in self._virtual_ids or self._reopen):
            reader.close()  # never read our own virtual pad; or the user picked another controller
        self._reopen = False
        if reader.opened is None and self.pads:
            pick = next((p for p in self.pads if self.prefer_name and p.name == self.prefer_name), self.pads[0])
            if reader.open(pick.instance_id):
                self.opened = reader.opened
                self._say_opened()

    def _say_opened(self) -> None:
        self.log(f"Co-pilot: reading your controller '{self.opened.name}'. Touch it to take over; "
                 f"it goes back to the AI after {self.mixer.idle_s:g} s without input, or hold L3+R3.")

    def _announce(self, who: str) -> None:
        if who == "player":
            self.log("Co-pilot: YOU have the controller - the AI is paused.")
        else:
            self.log("Co-pilot: control is back with the AI.")
        try:
            self.on_change(who)
        except Exception:  # noqa: BLE001
            log.exception("co-pilot callback failed")


class PlayerWatch(Copilot):
    """Only notices that the player presses something on their own controller, so that a goal without AI can stop at
    once. Nothing is passed on. A controller that is connected straight to the console cannot be seen from here."""

    def __init__(self, log_fn: Callable[[str], None] = lambda m: None, reader_factory: Callable[[], object] = SdlPadReader) -> None:
        super().__init__(lambda: None, log_fn=log_fn, idle_s=1.0, reader_factory=reader_factory)

    def _say_opened(self) -> None:
        self.log(f"Leonida stops as soon as you press something on '{self.opened.name}'.")

    def _announce(self, who: str) -> None:
        """The agent says what it does about it."""
