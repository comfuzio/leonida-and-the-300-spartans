"""Virtual controllers through VIIPER (https://github.com/Alia5/VIIPER): Xbox 360, DualShock 4 or DualSense.

VIIPER is a separate program (GPL-3.0) that emulates USB controllers through USB/IP; Leonida only
talks to it over its local TCP API, the same way it uses the ViGEmBus driver, and contains none of its
code. On Linux it plugs the controller in with the kernel's own USB/IP client (module ``vhci-hcd`` and the
``usbip`` tool), which needs root: VIIPER's installer sets it up as a system service (see the README).
On Windows install it with winget (``winget install Alia5.VIIPER``, VIIPER 0.10+), its official installer
(PowerShell: ``irm https://alia5.github.io/VIIPER/stable/install.ps1 | iex``) or the release binary
(``viiper-windows-amd64.exe install``); restart Windows when it asks, to finish the usbip-win2 driver. Keep it
running (tray icon, or ``viiper server``).

Protocol (VIIPER 0.9 and 0.10; 0.10 changed only the DualSense feedback packets, which we read from 0.10 on):
* API requests on 127.0.0.1:3242, one per TCP connection: ``<path> [payload]\\0``; the reply is one
  JSON value, ended by the server closing the connection. Errors are ``{"status", "title", "detail"}``.
* ``bus/create`` -> ``{"busId"}``; ``bus/{bus}/add {"type": ...}`` -> ``{"devId", ...}``.
* Within 5 s a second, long-lived connection sends ``bus/{bus}/{dev}\\0`` and then raw little-endian
  input packets; the server sends feedback (rumble, LEDs) back: we keep the rumble (``Rumble``).
* ``bus/remove {bus}`` unplugs the bus with its devices.

The rest of the app uses Xbox button names and "positive Y = up" sticks; the PlayStation encoders
translate (A=Cross, B=Circle, X=Square, Y=Triangle, BACK=Touchpad click, START=Options, Y flipped).
"""

from __future__ import annotations

import json
import logging
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from collections import deque
from pathlib import Path

log = logging.getLogger(__name__)

HOST = "127.0.0.1"
PORT = 3242
SEND_TIMEOUT = 2.0  # seconds; VIIPER reads input at about 1 kHz, so a stalled send means it is gone
KINDS = {"xbox": "xbox360", "ds4": "dualshock4", "dualsense": "dualsense"}
INSTALL_CMD = "winget install Alia5.VIIPER"
INSTALL_CMD_ALT = "irm https://alia5.github.io/VIIPER/stable/install.ps1 | iex"
INSTALL_HINT = ("VIIPER is not running. Install or update it in PowerShell with: "
                f"{INSTALL_CMD} (or its own installer: {INSTALL_CMD_ALT}) - restart Windows when it says so, "
                "to finish the usbip-win2 driver. "
                "Or download viiper-windows-amd64.exe from github.com/Alia5/VIIPER/releases and run it with "
                "'install'. Then start VIIPER (tray icon) and try again.")
LINUX_INSTALL_CMD = "curl -fsSL https://alia5.github.io/VIIPER/stable/install.sh | sh"
LINUX_START_CMD = "sudo systemctl start viiper"
LINUX_INSTALL_HINT = (f"VIIPER is not running. If it is installed, start it with: {LINUX_START_CMD}. "
                      f"If not, install or update it with: {LINUX_INSTALL_CMD} - this also sets up the usbip tool, "
                      "the vhci-hcd kernel module and the service. See the README's Linux section.")
USBIP_HINT = ("The usbip tool is missing or does not fit your kernel. Install it (Ubuntu: "
              "sudo apt install linux-tools-$(uname -r); Debian, Arch, Fedora: package usbip) and try again.")
VHCI = Path("/sys/devices/platform/vhci_hcd.0")  # there once the kernel's USB/IP client is loaded


def install_hint(platform: str | None = None) -> str:
    return LINUX_INSTALL_HINT if (platform or sys.platform).startswith("linux") else INSTALL_HINT


def _usbip_works() -> bool:
    """Ubuntu's usbip command only starts the one of the running kernel, which may not be installed."""
    path = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"  # as the service sees it
    exe = shutil.which("usbip", path=path)
    try:
        return exe is not None and subprocess.run([exe, "version"], env={"PATH": path}, capture_output=True,
                                                  timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def attach_problem() -> tuple[str, str]:
    """Linux: what will keep VIIPER from plugging a controller in, and the command against it ("" if nothing)."""
    if not VHCI.exists():
        return ("The kernel module vhci-hcd is not loaded. Load it now and at every start with:",
                "sudo modprobe vhci-hcd && echo vhci-hcd | sudo tee /etc/modules-load.d/viiper.conf")
    if not _usbip_works():
        return USBIP_HINT, "sudo apt install linux-tools-$(uname -r)"
    return "", ""


def attach_hint() -> str:
    """Linux: why a running VIIPER could not plug the controller in."""
    text, command = attach_problem()
    if text:
        return text if text == USBIP_HINT else f"{text} {command}"
    return ("Plugging in needs root, so VIIPER has to run as the system service: quit a VIIPER that you started "
            f"yourself, then: {LINUX_START_CMD}.")

# ------------------------------------------------------------------ encoders
_XBOX_BITS = {"DPAD_UP": 0x0001, "DPAD_DOWN": 0x0002, "DPAD_LEFT": 0x0004, "DPAD_RIGHT": 0x0008,
              "START": 0x0010, "BACK": 0x0020, "L3": 0x0040, "R3": 0x0080, "LB": 0x0100, "RB": 0x0200,
              "A": 0x1000, "B": 0x2000, "X": 0x4000, "Y": 0x8000}
# PlayStation button bits are the same on DualShock 4 (u16) and DualSense (u32) for these names.
_PS_BITS = {"X": 0x0010, "A": 0x0020, "B": 0x0040, "Y": 0x0080, "LB": 0x0100, "RB": 0x0200,
            "START": 0x2000, "L3": 0x4000, "R3": 0x8000}
_PS_L2, _PS_R2 = 0x0400, 0x0800
_DS4_TOUCH, _DS5_TOUCH = 0x0002, 0x00020000
_DPAD_BITS = {"DPAD_UP": 0x01, "DPAD_DOWN": 0x02, "DPAD_LEFT": 0x04, "DPAD_RIGHT": 0x08}
TRIGGER_CLICK = 0.05  # a real pad also reports L2/R2 as pressed buttons once the trigger moves


def _c(v: float) -> float:
    return -1.0 if v < -1 else 1.0 if v > 1 else float(v)


def _i16(v: float) -> int:
    return int(round(_c(v) * 32767))


def _i8(v: float) -> int:
    return max(-128, min(127, int(round(_c(v) * 127))))


def _u8(v: float) -> int:
    return int(round(max(0.0, min(1.0, float(v))) * 255))


def encode_xbox360(s) -> bytes:
    """20 bytes: buttons u32, LT u8, RT u8, LX LY RX RY i16 (positive Y = up, as XInput), 6 reserved."""
    buttons = sum(bit for name, bit in _XBOX_BITS.items() if name in s.buttons)
    return struct.pack("<IBBhhhh6x", buttons, _u8(s.lt), _u8(s.rt), _i16(s.lx), _i16(s.ly), _i16(s.rx), _i16(s.ry))


def _ps_common(s, touch_bit: int) -> tuple[int, int]:
    buttons = sum(bit for name, bit in _PS_BITS.items() if name in s.buttons)
    if "BACK" in s.buttons:
        buttons |= touch_bit
    if s.lt > TRIGGER_CLICK:
        buttons |= _PS_L2
    if s.rt > TRIGGER_CLICK:
        buttons |= _PS_R2
    dpad = sum(bit for name, bit in _DPAD_BITS.items() if name in s.buttons)
    return buttons, dpad


def _sticks(s) -> tuple[int, int, int, int]:
    # PlayStation stick Y grows downward: flip so "positive = up" holds everywhere in the app.
    return _i8(s.lx), _i8(-s.ly), _i8(s.rx), _i8(-s.ry)


_REST_ACCEL_Z = -8192  # lying flat on a table


def encode_ds4(s) -> bytes:
    """31 bytes: LX LY RX RY i8, buttons u16, dpad u8, L2 R2 u8, two touch points (u16 x, u16 y, bool),
    gyro xyz i16, accel xyz i16."""
    buttons, dpad = _ps_common(s, _DS4_TOUCH)
    return struct.pack("<bbbbHBBB HH? HH? hhh hhh".replace(" ", ""), *_sticks(s), buttons, dpad,
                       _u8(s.lt), _u8(s.rt), 0, 0, False, 0, 0, False, 0, 0, 0, 0, 0, _REST_ACCEL_Z)


def encode_dualsense(s) -> bytes:
    """33 bytes: as DualShock 4 but with u32 buttons."""
    buttons, dpad = _ps_common(s, _DS5_TOUCH)
    return struct.pack("<bbbbIBBB HH? HH? hhh hhh".replace(" ", ""), *_sticks(s), buttons, dpad,
                       _u8(s.lt), _u8(s.rt), 0, 0, False, 0, 0, False, 0, 0, 0, 0, 0, _REST_ACCEL_Z)


class _Neutral:
    lx = ly = rx = ry = lt = rt = 0.0
    buttons: frozenset = frozenset()


FEEDBACK_SIZE = {"xbox": 2, "ds4": 8, "dualsense": 31}  # bytes a packet


def decode_rumble(kind: str, p: bytes) -> float | None:
    """How strong a feedback packet makes the controller vibrate (0 to 1); None: it says nothing about that."""
    if kind == "xbox":
        return max(p[0], p[1]) / 255
    if kind == "ds4":
        return max(p[1], p[2]) / 255 if p[0] & 0x01 else None
    if not p[0] & 0x03:  # DualSense: neither rumble bit means it is off
        return 0.0
    return min(1.0, max(p[3], p[4]) / 255 * (1 if p[2] & 0x04 else 2))  # without "improved rumble": half scale


class Rumble:
    """The vibration the game sent in the last seconds, from any thread."""

    def __init__(self, keep_s: float = 30.0) -> None:
        self._keep = keep_s
        self._lock = threading.Lock()
        self._changes: deque[tuple[float, float]] = deque([(float("-inf"), 0.0)])  # since when, how strong

    def add(self, strength: float, now: float) -> None:
        with self._lock:
            if strength != self._changes[-1][1]:
                self._changes.append((now, strength))
            while len(self._changes) > 1 and self._changes[1][0] < now - self._keep:
                self._changes.popleft()

    def mean(self, start: float, end: float) -> float:
        """Average strength between two times (time.monotonic)."""
        if end <= start:
            return 0.0
        with self._lock:
            steps = list(self._changes)
        total = 0.0
        for (since, strength), until in zip(steps, [t for t, _ in steps[1:]] + [end]):
            total += strength * max(0.0, min(until, end) - max(since, start))
        return total / (end - start)

    def pulses(self, now: float, gap: float = 0.35) -> list[tuple[float, float, float]]:
        """Begin, end and highest strength of each pulse; breaks shorter than ``gap`` belong to it."""
        with self._lock:
            steps = list(self._changes)
        found: list[tuple[float, float, float]] = []
        for (begin, strength), end in zip(steps, [t for t, _ in steps[1:]] + [now]):
            if strength <= 0:
                continue
            if found and begin - found[-1][1] < gap:
                found[-1] = (found[-1][0], end, max(found[-1][2], strength))
            else:
                found.append((begin, end, strength))
        return found

    def since(self, start: float) -> list[tuple[float, float]]:
        with self._lock:
            return [c for c in self._changes if c[0] >= start]


ENCODERS = {"xbox": encode_xbox360, "ds4": encode_ds4, "dualsense": encode_dualsense}


# -------------------------------------------------------------------- client
class ViiperError(RuntimeError):
    pass


def request(path: str, payload=None, host: str = HOST, port: int = PORT, timeout: float = 3.0):
    """One API call on its own connection. Raises ViiperError (with a plain-language message when the
    server is not running) or returns the decoded JSON reply."""
    body = path if payload is None else f"{path} {payload if isinstance(payload, str) else json.dumps(payload)}"
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.sendall(body.encode() + b"\0")
            chunks = []
            while True:
                data = sock.recv(65536)
                if not data:
                    break
                chunks.append(data)
    except ConnectionRefusedError as exc:
        raise ViiperError(install_hint()) from exc
    except OSError as exc:
        raise ViiperError(f"Could not talk to VIIPER on {host}:{port}: {exc}") from exc
    raw = b"".join(chunks).strip(b"\0 \r\n")
    try:
        reply = json.loads(raw.decode() or "null")
    except ValueError as exc:
        raise ViiperError(f"VIIPER sent an unexpected reply to {path!r}: {raw[:200]!r}") from exc
    if isinstance(reply, dict) and "status" in reply and "title" in reply:
        raise ViiperError(f"VIIPER: {reply.get('title')} - {reply.get('detail', '')} ({path})".strip())
    return reply


def version(host: str = HOST, port: int = PORT) -> str:
    """VIIPER's version string, e.g. '0.9.0' (raises ViiperError when it is not running)."""
    reply = request("ping", host=host, port=port)
    return str((reply or {}).get("version", "")) if isinstance(reply, dict) else ""


class ViiperPad:
    """One virtual controller on its own VIIPER bus. ``send(state)`` writes the whole pad state; the
    controller is unplugged by ``close()`` (or when the connection drops, after VIIPER's timeout)."""

    def __init__(self, kind: str, host: str = HOST, port: int = PORT, settle: float = 1.0) -> None:
        if kind not in KINDS:
            raise ValueError(f"kind must be one of {sorted(KINDS)}")
        self.kind, self.host, self.port = kind, host, port
        self._encode = ENCODERS[kind]
        self._lock = threading.Lock()
        self._sock: socket.socket | None = None
        self.version = version(host, port)
        self.rumble = Rumble()
        self.bus = int(request("bus/create", host=host, port=port)["busId"])
        try:
            dev = request(f"bus/{self.bus}/add", {"type": KINDS[kind]}, host=host, port=port)
            self.dev = str(dev["devId"])
            sock = socket.create_connection((host, port), timeout=3.0)
            sock.sendall(f"bus/{self.bus}/{self.dev}\0".encode())
            sock.settimeout(SEND_TIMEOUT)  # without it a VIIPER that hangs would block Stop as well
            self._sock = sock
        except Exception:
            self._remove_bus()
            raise
        self._drainer = threading.Thread(target=self._drain, name="ViiperFeedback", daemon=True)
        self._drainer.start()
        self.send(_Neutral())
        time.sleep(settle)  # let Windows/Linux finish plugging in the new USB device before input
        log.info("VIIPER %s: %s on bus %s, device %s", self.version, KINDS[kind], self.bus, self.dev)

    def _drain(self) -> None:
        """Read the feedback, so the server never blocks on a full socket, and keep the rumble."""
        sock = self._sock
        size, buf = FEEDBACK_SIZE[self.kind], b""
        # before 0.10 the DualSense packets were different
        known = self.kind != "dualsense" or not self.version.lstrip("v").startswith("0.9")
        while sock is not None:
            try:
                data = sock.recv(4096)
                if not data:
                    self.rumble.add(0.0, time.monotonic())
                    return  # VIIPER closed the stream
            except TimeoutError:
                continue  # no feedback for a while: normal
            except OSError:
                self.rumble.add(0.0, time.monotonic())
                return
            if not known:
                continue
            buf += data
            while len(buf) >= size:
                packet, buf = buf[:size], buf[size:]
                strength = decode_rumble(self.kind, packet)
                if strength is not None:
                    self.rumble.add(strength, time.monotonic())

    def send(self, state) -> None:
        packet = self._encode(state)
        with self._lock:
            if self._sock is None:
                raise ViiperError("VIIPER controller is closed")
            try:
                self._sock.sendall(packet)
            except OSError as exc:
                raise ViiperError(f"Lost the connection to VIIPER: {exc}") from exc

    def _remove_bus(self) -> None:
        try:
            request("bus/remove", str(self.bus), host=self.host, port=self.port)
        except ViiperError as exc:
            log.debug("VIIPER bus %s not removed: %s", self.bus, exc)

    def close(self) -> None:
        with self._lock:
            sock, self._sock = self._sock, None
        if sock is None:
            return
        # End our side cleanly (FIN) and let the feedback reader drain until VIIPER closes too. Closing
        # with unread feedback would make Windows reset the connection and could drop the last
        # (neutral) packet still in flight.
        try:
            sock.shutdown(socket.SHUT_WR)
        except OSError:
            pass  # the other side has closed it already
        self._drainer.join(timeout=1.0)
        try:
            sock.close()
        finally:
            self._remove_bus()
