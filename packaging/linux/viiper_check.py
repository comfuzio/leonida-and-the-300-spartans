"""On a Linux PC where VIIPER runs: plug in Leonida's DualSense and Xbox 360 pads through it, press every
button, move the sticks and triggers, read all of it back from the kernel, let the controller vibrate the
way a game does, and unplug. The same once more through SDL, the library chiaki-ng and most games read
controllers with. Ends with an error if anything is missing.

Needs no root itself, only read and write access to the new /dev/input/event* files (a desktop session gives
that to the user who is logged in)."""

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import evdev  # noqa: E402  (comes with pynput on Linux)
from evdev import ecodes as e  # noqa: E402

import viiper_pad  # noqa: E402
from controller import BUTTONS, Controller  # noqa: E402
from copilot import SdlPadReader  # noqa: E402

DPAD = {"DPAD_UP": (e.ABS_HAT0Y, -1), "DPAD_DOWN": (e.ABS_HAT0Y, 1),
        "DPAD_LEFT": (e.ABS_HAT0X, -1), "DPAD_RIGHT": (e.ABS_HAT0X, 1)}
SHARED = {"A": e.BTN_SOUTH, "B": e.BTN_EAST, "LB": e.BTN_TL, "RB": e.BTN_TR, "L3": e.BTN_THUMBL,
          "R3": e.BTN_THUMBR, "START": e.BTN_START}
KEYS = {  # the codes of the kernel's own drivers for these controllers
    "xbox": {**SHARED, "X": e.BTN_X, "Y": e.BTN_Y, "BACK": e.BTN_SELECT},  # xpad
    "dualsense": {**SHARED, "X": e.BTN_WEST, "Y": e.BTN_NORTH, "BACK": e.BTN_LEFT},  # hid-playstation
}
KEYS["ds4"] = KEYS["dualsense"]
DRIVER = {"xbox": "xpad", "dualsense": "playstation", "ds4": "playstation"}
failures: list[str] = []


def check(ok: bool, what: str) -> None:
    print("  ok  " if ok else "  FAIL", what)
    if not ok:
        failures.append(what)


def wait(cond, timeout: float = 2.0):
    end = time.monotonic() + timeout
    while not (found := cond()) and time.monotonic() < end:
        time.sleep(0.02)
    return found


def driver(dev: evdev.InputDevice) -> str:
    """The kernel driver behind an input device: the nearest parent that has one."""
    for folder in Path(f"/sys/class/input/{Path(dev.path).name}/device").resolve().parents:
        if (folder / "driver").exists():
            return (folder / "driver").resolve().name
    return "?"


def check_sdl(pad: Controller, kind: str, sdl: SdlPadReader, old: set[int]) -> None:
    ident = wait(lambda: next((p for p in sdl.pads() if p.instance_id not in old), None), 5.0)
    if not ident or not sdl.open(ident.instance_id):
        check(False, f"{kind}: SDL knows it as a game controller")
        return
    lib = sdl.sdl
    v = lib.SDL_version()
    lib.SDL_GetVersion(v)
    path = (lib.SDL_GameControllerPath(sdl._ctrl) or b"").decode()
    print(f"  SDL {v.major}.{v.minor}.{v.patch}: '{ident.name}' {path}")
    # Through /dev/input SDL has no touchpad click; it needs the controller's /dev/hidraw file for that (and
    # an SDL built with HIDAPI, which the one of pysdl2-dll is not).
    skip = {"BACK"} if kind != "xbox" and "hidraw" not in path else set()
    if skip:
        print("  NOTE no touchpad click here: SDL cannot use the controller's hidraw file")
    missing = []
    for name in BUTTONS:
        pad.hold(name)
        if not wait(lambda n=name: (s := sdl.read()) is not None and s.buttons == {n}, 1.0):
            missing.append(name)
        pad.release(name)
        wait(lambda: (s := sdl.read()) is not None and not s.buttons, 1.0)
    check(set(missing) <= skip, f"{kind}: SDL sees every button" + (f", except {missing}" if missing else ""))
    pad.set_axes(lx=1.0, ly=1.0, rx=-1.0, ry=-1.0, lt=1.0, rt=1.0)

    def moved():
        s = sdl.read()
        return s and min(s.lx, s.ly, -s.rx, -s.ry, s.lt, s.rt) > 0.97
    check(bool(wait(moved)), f"{kind}: SDL sees both sticks and triggers {sdl.read()}")
    pad.release_all()
    start = time.monotonic()
    lib.SDL_GameControllerRumble(sdl._ctrl, 0xC000, 0x4000, 300)

    def pulse():
        sdl.read()  # SDL sends and ends the vibration while it is polled
        return [s > 0 for _, s in pad.rumble.since(start)] == [True, False]
    check(bool(wait(pulse)), f"{kind}: vibration through SDL {[round(s, 2) for _, s in pad.rumble.since(start)]}")
    sdl.close()


def main() -> int:
    print("VIIPER", viiper_pad.version())
    sdl = SdlPadReader()
    for hint in (b"SDL_JOYSTICK_HIDAPI_PS5_RUMBLE", b"SDL_JOYSTICK_HIDAPI_PS4_RUMBLE"):
        sdl.sdl.SDL_SetHint(hint, b"1")  # as chiaki-ng does; Leonida itself only reads controllers
    sdl._buttons[sdl.sdl.SDL_CONTROLLER_BUTTON_BACK] = "BACK"  # the Xbox pad's
    for kind in ("dualsense", "xbox", "ds4"):
        print(f"== {kind}")
        before = set(evdev.list_devices())
        old = {p.instance_id for p in sdl.pads()}
        pad = Controller(pad_type=f"viiper:{kind}")
        if pad.dry_run:
            check(False, f"{kind}: plug in - {pad.hint or pad.error}")
            continue
        new: list[evdev.InputDevice] = []

        def gamepad():
            new[:] = [evdev.InputDevice(p) for p in sorted(set(evdev.list_devices()) - before)]
            return next((d for d in new if e.BTN_SOUTH in d.capabilities().get(e.EV_KEY, [])), None)

        dev = wait(gamepad, 10.0)
        time.sleep(0.5)  # a DualSense is several devices (buttons, touchpad, motion): let all of them come
        dev = gamepad()
        for d in new:
            print(f"  {d.path}: '{d.name}' {d.info.vendor:04x}:{d.info.product:04x} driver {driver(d)}")
        if dev is None:
            check(False, f"{kind}: the kernel shows a gamepad")
            pad.close()
            continue
        check(DRIVER[kind] in driver(dev), f"{kind}: driver {DRIVER[kind]}")

        def pressed() -> set[int]:
            return {code for d in new for code in d.active_keys()}

        for name, code in KEYS[kind].items():
            pad.hold(name)
            down = wait(lambda c=code: c in pressed())
            pad.release(name)
            up = wait(lambda c=code: c not in pressed())
            check(bool(down and up), f"{kind}: {name} arrives as {evdev.ecodes.bytype[e.EV_KEY][code]}")
        for name, (axis, value) in DPAD.items():
            pad.hold(name)
            down = wait(lambda a=axis, v=value: dev.absinfo(a).value == v)
            pad.release(name)
            check(bool(down and wait(lambda a=axis: dev.absinfo(a).value == 0)), f"{kind}: {name}")
        # "up" is +1 in Leonida and the smallest value in the kernel
        for name, axis, value, low in (("lx", e.ABS_X, 1.0, False), ("ly", e.ABS_Y, 1.0, True),
                                       ("rx", e.ABS_RX, 1.0, False), ("ry", e.ABS_RY, 1.0, True),
                                       ("lt", e.ABS_Z, 1.0, False), ("rt", e.ABS_RZ, 1.0, False)):
            pad.set_axes(**{name: value})
            info = dev.absinfo(axis)
            margin = (info.max - info.min) * 0.01

            def there(a=axis, low=low, margin=margin):
                i = dev.absinfo(a)
                return i.value <= i.min + margin if low else i.value >= i.max - margin
            ok = wait(there)
            check(bool(ok), f"{kind}: {name} = {value} arrives as {dev.absinfo(axis).value} ({info.min} to {info.max})")
            pad.set_axes(**{name: 0.0})

        # vibration: what a Remote Play app does when the game asks for it
        if e.EV_FF not in dev.capabilities():
            check(False, f"{kind}: can vibrate")
        else:
            start = time.monotonic()
            effect = dev.upload_effect(evdev.ff.Effect(e.FF_RUMBLE, -1, 0, evdev.ff.Trigger(0, 0),
                                                       evdev.ff.Replay(1000, 0), evdev.ff.EffectType(
                                                           ff_rumble_effect=evdev.ff.Rumble(0xC000, 0x4000))))
            dev.write(e.EV_FF, effect, 1)
            felt = wait(lambda: any(s > 0 for _, s in pad.rumble.since(start)))
            time.sleep(0.2)
            dev.write(e.EV_FF, effect, 0)
            stopped = wait(lambda: pad.rumble.since(start)[-1:] and pad.rumble.since(start)[-1][1] == 0)
            strengths = [round(s, 2) for _, s in pad.rumble.since(start)]
            check(bool(felt and stopped), f"{kind}: Leonida feels the vibration start and stop {strengths}")

        check_sdl(pad, kind, sdl, old)
        path = dev.path
        for d in new:
            d.close()
        pad.close()
        check(bool(wait(lambda p=path: p not in evdev.list_devices(), 5.0)), f"{kind}: unplugged")
    print("VIIPER CHECK", f"FAILED: {len(failures)}" if failures else "DONE")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
