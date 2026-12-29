"""VIIPER backend: packet encoders and the TCP protocol, against a small fake VIIPER server (no driver)."""

import json
import socket
import struct
import threading
import time

import pytest

import viiper_pad
from controller import Controller, PadState, driver_hint


def test_xbox360_packet():
    s = PadState(lx=1.0, ly=-1.0, rx=0.5, ry=0.0, lt=1.0, rt=0.5, buttons={"A", "START", "DPAD_UP", "LB"})
    p = viiper_pad.encode_xbox360(s)
    assert len(p) == 20
    buttons, lt, rt, lx, ly, rx, ry = struct.unpack_from("<IBBhhhh", p)
    assert buttons == 0x1000 | 0x0010 | 0x0001 | 0x0100
    assert (lt, rt, lx, ly, rx, ry) == (255, 128, 32767, -32767, 16384, 0)  # positive Y = up, as XInput
    assert p[14:] == bytes(6)


def test_dualshock4_packet():
    s = PadState(lx=-1.0, ly=1.0, lt=0.6, buttons={"A", "B", "X", "Y", "START", "BACK", "DPAD_LEFT", "R3"})
    p = viiper_pad.encode_ds4(s)
    assert len(p) == 31
    lx, ly, rx, ry, buttons, dpad, l2, r2 = struct.unpack_from("<bbbbHBBB", p)
    assert (lx, ly, rx, ry) == (-127, -127, 0, 0)  # stick up = negative on PlayStation pads
    # Cross Circle Square Triangle Options Touchpad R3, and L2 as a button because the trigger moved
    assert buttons == 0x20 | 0x40 | 0x10 | 0x80 | 0x2000 | 0x0002 | 0x8000 | 0x0400
    assert dpad == 0x04 and (l2, r2) == (153, 0)
    assert struct.unpack_from("<h", p, 29)[0] == -8192  # resting accelerometer


def test_dualsense_packet():
    p = viiper_pad.encode_dualsense(PadState(ry=-0.5, rt=1.0, buttons={"BACK", "RB", "DPAD_DOWN", "DPAD_RIGHT"}))
    assert len(p) == 33
    lx, ly, rx, ry, buttons, dpad, l2, r2 = struct.unpack_from("<bbbbIBBB", p)
    assert ry == 64 and buttons == 0x00020000 | 0x0200 | 0x0800 and dpad == 0x0A and r2 == 255
    assert len(viiper_pad.encode_dualsense(PadState())) == 33


class FakeViiper:
    """Speaks VIIPER's API: NUL-terminated requests, JSON reply, then close; device streams stay open."""

    def __init__(self):
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.requests: list[str] = []
        self.packets: list[bytes] = []
        self.streams: list[str] = []
        self.conns: list[socket.socket] = []
        self.buses = 0
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                conn, _ = self.srv.accept()
            except OSError:
                return
            threading.Thread(target=self._handle, args=(conn,), daemon=True).start()

    def _handle(self, conn):
        data = b""
        while b"\0" not in data:
            chunk = conn.recv(1024)
            if not chunk:
                return
            data += chunk
        line, rest = data.split(b"\0", 1)
        text = line.decode()
        path, _, payload = text.partition(" ")
        self.requests.append(text)
        if path == "ping":
            reply = {"server": "VIIPER", "version": "0.9.0"}
        elif path == "bus/create":
            self.buses += 1
            reply = {"busId": self.buses}
        elif path.endswith("/add"):
            kind = json.loads(payload)["type"]
            if kind not in ("xbox360", "dualshock4", "dualsense"):
                reply = {"status": 400, "title": "Bad Request", "detail": f"unknown type {kind}"}
            else:
                reply = {"busId": int(path.split("/")[1]), "devId": "1", "type": kind}
        elif path == "bus/remove":
            reply = {"busId": int(payload)}
        elif path.count("/") == 2 and path.split("/")[2].isdigit():  # device stream bus/{b}/{d}
            self.streams.append(path)
            conn.sendall(b"\x00\x00")  # some feedback, which the client must drain
            self.conns.append(conn)
            buf = rest
            while True:
                try:
                    chunk = conn.recv(4096)
                except OSError:
                    break
                if not chunk:
                    break
                buf += chunk
            self.packets.append(buf)
            conn.close()
            return
        else:
            reply = {"status": 404, "title": "Not Found", "detail": path}
        conn.sendall(json.dumps(reply).encode())
        conn.close()

    def close(self):
        self.srv.close()


@pytest.fixture
def fake(monkeypatch):
    f = FakeViiper()
    monkeypatch.setattr(viiper_pad, "PORT", f.port)
    monkeypatch.setattr(viiper_pad.ViiperPad.__init__, "__defaults__", ("127.0.0.1", f.port, 0.0))
    yield f
    f.close()


def _wait(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not cond():
        time.sleep(0.01)
    return cond()


def test_pad_lifecycle(fake):
    pad = viiper_pad.ViiperPad("dualsense")
    assert pad.version == "0.9.0" and pad.bus == 1 and pad.dev == "1"
    assert fake.requests[:3] == ["ping", "bus/create", 'bus/1/add {"type": "dualsense"}']
    assert _wait(lambda: fake.streams == ["bus/1/1"])
    pad.send(PadState(buttons={"A"}))
    pad.close()
    assert _wait(lambda: fake.packets) and _wait(lambda: "bus/remove 1" in fake.requests)
    stream = fake.packets[0]
    assert len(stream) == 66  # the neutral packet at plug-in, then ours
    assert struct.unpack_from("<I", stream, 33 + 4)[0] == 0x20  # Cross
    pad.close()  # twice is harmless
    with pytest.raises(viiper_pad.ViiperError):
        pad.send(PadState())


def test_errors_are_plain(fake):
    with pytest.raises(viiper_pad.ViiperError, match="Not Found"):
        viiper_pad.request("nope", port=fake.port)
    free = socket.create_server(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    with pytest.raises(viiper_pad.ViiperError, match="alia5.github.io/VIIPER/stable/install"):
        viiper_pad.request("ping", port=port)
    with pytest.raises(ValueError):
        viiper_pad.ViiperPad("gamecube")


def test_controller_uses_viiper(fake):
    c = Controller(pad_type="viiper:xbox")
    assert not c.dry_run and c.error is None and c.hint == ""
    c.hold("START")
    c.release_all()
    c.close()
    assert _wait(lambda: fake.packets)
    stream = fake.packets[0]
    assert len(stream) % 20 == 0 and len(stream) >= 60
    assert struct.unpack_from("<I", stream, 20)[0] == 0x0010  # START pressed
    assert stream[-20:] == bytes(20)  # released: neutral pad last


def test_controller_without_viiper_explains(monkeypatch):
    free = socket.create_server(("127.0.0.1", 0))
    port = free.getsockname()[1]
    free.close()
    monkeypatch.setattr(viiper_pad.ViiperPad.__init__, "__defaults__", ("127.0.0.1", port, 0.0))
    c = Controller(pad_type="viiper:dualsense")
    assert c.dry_run and c.missing_driver and viiper_pad.install_hint() in c.hint
    assert viiper_pad.INSTALL_CMD in driver_hint("VIIPER unavailable: boom", platform="win32")
    assert "winget install Alia5.VIIPER" in viiper_pad.INSTALL_HINT  # winget package since VIIPER 0.10
    assert viiper_pad.INSTALL_CMD_ALT in viiper_pad.INSTALL_HINT  # official installer stays as a fallback
    c.close()


def test_linux_hints(monkeypatch, tmp_path):
    hint = driver_hint("VIIPER unavailable: boom", platform="linux")
    assert "systemctl start viiper" in hint and "install.sh" in hint
    assert "winget" not in hint and "Windows" not in hint and "PowerShell" not in hint
    # VIIPER runs but the kernel refuses the controller: say what is missing
    refused = "VIIPER: Conflict - Failed to auto-attach device: exit status 1 (bus/1/add)"
    monkeypatch.setattr(viiper_pad, "VHCI", tmp_path / "missing")
    assert "sudo modprobe vhci-hcd" in driver_hint(refused, platform="linux")
    monkeypatch.setattr(viiper_pad, "VHCI", tmp_path)
    monkeypatch.setattr(viiper_pad, "_usbip_works", lambda: False)
    assert "usbip tool is missing" in driver_hint(refused, platform="linux")
    monkeypatch.setattr(viiper_pad, "_usbip_works", lambda: True)
    assert "needs root" in driver_hint(refused, platform="linux")
    assert "winget" in driver_hint(refused, platform="win32")


def test_rumble_is_read(fake):
    pad = viiper_pad.ViiperPad("xbox")
    assert _wait(lambda: fake.conns)
    start = time.monotonic()
    fake.conns[0].sendall(b"\x33\xff\x10")  # one packet and the start of the next
    assert _wait(lambda: pad.rumble.since(start))
    fake.conns[0].sendall(b"\x00")
    assert _wait(lambda: len(pad.rumble.since(start)) == 2)
    assert [round(s, 2) for _, s in pad.rumble.since(start)] == [1.0, 0.06]
    pad.close()


def test_rumble_packets():
    d = viiper_pad.decode_rumble
    assert d("ds4", bytes([1, 51, 0, 0, 0, 0, 0, 0])) == pytest.approx(0.2)
    assert d("ds4", bytes([2, 51, 0, 9, 9, 9, 0, 0])) is None  # only the light changed
    sense = lambda *head: bytes(head) + bytes(26)  # noqa: E731
    assert d("dualsense", sense(0x03, 0, 0x04, 0, 51)) == pytest.approx(0.2)
    assert d("dualsense", sense(0x01, 0, 0, 0, 51)) == pytest.approx(0.4)  # half scale
    assert d("dualsense", sense(0x0C, 0, 0x04, 90, 90)) == 0.0


def test_rumble_mean():
    r = viiper_pad.Rumble(keep_s=10)
    assert r.mean(0.0, 5.0) == 0.0
    r.add(1.0, 1.0)
    r.add(1.0, 1.5)
    r.add(0.0, 2.0)
    assert r.mean(0.0, 4.0) == pytest.approx(0.25) and r.mean(1.0, 2.0) == pytest.approx(1.0)
    assert r.mean(3.0, 3.0) == 0.0
    r.add(0.5, 100.0)
    assert r.since(0.0) == [(2.0, 0.0), (100.0, 0.5)] and r.mean(99.0, 101.0) == pytest.approx(0.25)
