"""Co-pilot: handover logic and the passthrough thread, with fake controllers (no SDL, no driver)."""

import time

from controller import Controller, PadState
from copilot import Copilot, CopilotMixer, PadInfo, is_active


def test_activity_threshold():
    assert not is_active(PadState()) and not is_active(PadState(lx=0.2, ry=-0.2, lt=0.05))
    assert is_active(PadState(ly=0.5)) and is_active(PadState(rt=0.3)) and is_active(PadState(buttons={"A"}))


def test_player_takes_over_and_hands_back_when_idle():
    m = CopilotMixer(idle_s=3.0)
    assert m.step(0.0, PadState()).forward is None  # AI drives
    out = m.step(1.0, PadState(lx=-0.8))
    assert out.changed == "player" and out.forward.lx == -0.8 and m.player_has_control
    out = m.step(2.0, PadState())  # thumbs resting: still the player's, sticks centred
    assert out.changed == "" and out.forward == PadState() and m.player_has_control
    out = m.step(4.1, PadState())  # 3 s idle since the last input at t=1
    assert out.changed == "ai" and out.forward == PadState() and not m.player_has_control
    assert m.step(4.2, PadState()).forward is None


def test_l3_r3_hands_back_at_once_and_is_not_forwarded_after():
    m = CopilotMixer(idle_s=30.0)
    m.step(0.0, PadState(buttons={"A"}))
    m.step(0.5, PadState(buttons={"L3", "R3"}))
    assert m.player_has_control  # not held long enough yet
    out = m.step(1.6, PadState(buttons={"L3", "R3"}))
    assert out.changed == "ai" and not m.player_has_control
    assert m.step(1.7, PadState(buttons={"L3", "R3"})).forward is None  # still held: ignored
    assert m.step(1.8, PadState()).forward is None  # let go
    assert m.step(2.0, PadState(buttons={"B"})).changed == "player"  # next touch takes over again


def test_unplugged_controller_gives_control_back():
    m = CopilotMixer()
    m.step(0.0, PadState(ly=1.0))
    out = m.step(0.1, None)
    assert out.changed == "ai" and out.forward == PadState()
    assert m.step(0.2, None).forward is None


class FakeReader:
    def __init__(self, world):
        self.world = world  # {"pads": [PadInfo], "states": {id: PadState}}
        self.opened = None

    def pads(self):
        return list(self.world["pads"])

    def open(self, instance_id):
        self.opened = next(p for p in self.world["pads"] if p.instance_id == instance_id)
        return True

    def read(self):
        if self.opened is None:
            return None
        if self.opened not in self.world["pads"]:
            self.opened = None
            return None
        return self.world["states"].get(self.opened.instance_id, PadState())

    def close(self):
        self.opened = None

    def shutdown(self):
        self.opened = None


class LivePad:
    dry_run = False

    def __init__(self):
        self.states = []

    def set_state(self, s):
        self.states.append(s)


def _wait(cond, timeout=3.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end and not cond():
        time.sleep(0.01)
    return cond()


def test_copilot_passes_the_player_through_and_never_reads_its_own_pad():
    real = PadInfo(1, "DualSense Wireless Controller")
    world = {"pads": [real], "states": {}}
    pad, logs, changes = LivePad(), [], []
    cp = Copilot(pad_getter=lambda: pad, on_change=changes.append, log_fn=logs.append, idle_s=0.3,
                 reader_factory=lambda: FakeReader(world))
    cp.start()
    try:
        assert _wait(lambda: cp.opened == real)
        # Leonida plugs in its virtual DualSense: it appears with the same name but must be left out
        cp.expect_virtual_pad()
        virtual = PadInfo(2, "DualSense Wireless Controller")
        world["pads"].append(virtual)
        world["states"][2] = PadState(ly=1.0)  # the AI's own output - must never count as the player
        assert _wait(lambda: [p.instance_id for p in cp.pads] == [1])
        time.sleep(0.1)
        assert not cp.player_has_control and not pad.states
        world["states"][1] = PadState(rx=0.9, buttons={"START"})
        assert _wait(lambda: cp.player_has_control)
        assert _wait(lambda: any(s.rx == 0.9 and "START" in s.buttons for s in pad.states))
        world["states"][1] = PadState()
        assert _wait(lambda: not cp.player_has_control)
        assert changes[:2] == ["player", "ai"] and pad.states[-1] == PadState()
        assert any("YOU have the controller" in m for m in logs) and any("back with the AI" in m for m in logs)
    finally:
        cp.stop()


def test_copilot_without_sdl_reports_and_does_not_crash():
    def broken():
        raise ImportError("no SDL2")
    logs = []
    cp = Copilot(pad_getter=lambda: None, log_fn=logs.append, reader_factory=broken)
    cp.start()
    assert _wait(lambda: cp.error) and "Co-pilot unavailable" in logs[0]
    cp.stop()


def test_controller_set_state_replaces_everything():
    c = Controller(dry_run=True)
    c.hold("A")
    c.tap("B", 5.0)
    c.set_state(PadState(lx=2.0, rt=-1.0, buttons={"START", "BOGUS"}))
    s = c.state
    assert (s.lx, s.rt, s.buttons) == (1.0, 0.0, {"START"})  # clamped, unknown names dropped
    c.tick()
    assert c.state.buttons == {"START"}  # the old timed tap no longer releases anything
