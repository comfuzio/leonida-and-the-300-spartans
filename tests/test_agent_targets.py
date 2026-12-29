"""Queue / already-collected / incidental-pickup logic of the agent, without capture or Claude."""

from concurrent.futures import Future
from types import SimpleNamespace

from agent import Agent, AgentConfig, Callbacks
from claude_brain import BrainResult, Decision
from missions import MissionQueue, Target
from progress import ProgressStore
from reports import SessionRecorder


class FakePad:
    def __init__(self):
        self.state = SimpleNamespace(lx=0.0, ly=0.0, rx=0.0, ry=0.0, lt=0.0, rt=0.0, buttons=set())
        self.taps = []
        self.dry_run, self.blocked = False, frozenset()

    def release_all(self): pass
    def tap(self, b, s=0.1): self.taps.append(b)
    def hold(self, b): pass
    def release(self, b): pass
    def set_axes(self, **kw): pass
    def tick(self): pass


def decision(**kw) -> Decision:
    base = dict(observation="o", reasoning="r", action="wait", button="none", hold_seconds=1, speed=0.5,
                stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5, progress_note="n", target_status="working",
                pickups_seen=[], trophies_seen=[], needs_seen=[], hazards_seen=[])
    base.update(kw)
    return Decision(**base)


def make_agent(tmp_path, targets=None):
    logs = []
    store = ProgressStore(tmp_path / "p.json")
    rec = SessionRecorder(folder=tmp_path / "r")
    queue = MissionQueue(targets) if targets else None
    brain = SimpleNamespace(usage=SimpleNamespace(calls=0, cost_usd=0.0), model="m")
    a = Agent(AgentConfig(objective="single"), FakePad(), brain, None, Callbacks(log=logs.append),
              queue=queue, store=store, recorder=rec)
    if queue is not None:
        assert a._activate_next()
    return a, logs, store, rec


def feed(agent, d: Decision):
    f: Future = Future()
    f.set_result(BrainResult(d, 0.1, 0.0, 1, 1, "m"))
    agent._pending = f
    agent._pending_jpeg = b"jpg"
    agent._collect_planner()


def targets():
    return [Target("go 1", "Letter Scrap #1"), Target("go 2", "Letter Scrap #2"), Target("go 3", "Letter Scrap #3")]


def test_collect_advances_queue(tmp_path):
    a, logs, store, rec = make_agent(tmp_path, targets())
    feed(a, decision(action="complete", target_status="collected_now", pickups_seen=["Letter Scrap 1/50"]))
    assert store.is_done("Letter Scrap #1")
    assert a.target.name == "Letter Scrap #2" and a.cfg.objective == "go 2" and not a.paused
    assert rec.counts() == {"collected": 1}


def test_already_collected_moves_on(tmp_path):
    a, logs, store, rec = make_agent(tmp_path, targets())
    feed(a, decision(target_status="already_collected", observation="no glow at the bench"))
    assert a.queue.targets[0].status == "already_collected"
    assert store.get("Letter Scrap #1").how == "already"
    assert a.target.name == "Letter Scrap #2"


def test_incidental_pickup_skips_queued_target(tmp_path):
    a, logs, store, rec = make_agent(tmp_path, targets())
    for _ in range(3):  # the same toast on several frames counts once
        feed(a, decision(action="follow_gps", pickups_seen=["Letter Scrap #2"]))
    assert rec.counts() == {"incidental": 1}
    assert a.queue.targets[1].status == "collected"
    feed(a, decision(action="complete", target_status="collected_now"))
    assert a.target.name == "Letter Scrap #3"


def test_not_here_needs_confirmation(tmp_path):
    a, *_ = make_agent(tmp_path, targets())
    feed(a, decision(target_status="not_here"))
    assert a.target.name == "Letter Scrap #1"
    feed(a, decision(target_status="not_here"))
    assert a.queue.targets[0].status == "not_found" and a.target.name == "Letter Scrap #2"


def test_queue_finishes_and_pauses(tmp_path):
    a, logs, *_ = make_agent(tmp_path, [Target("go 1", "Letter Scrap #1")])
    feed(a, decision(action="complete", target_status="collected_now"))
    assert a.paused and a.target is None


def test_trophy_and_single_objective(tmp_path):
    a, logs, store, rec = make_agent(tmp_path)
    feed(a, decision(action="complete", trophies_seen=["Paper Trail"]))
    assert store.get("Paper Trail").kind == "trophy"
    assert a.paused and rec.counts() == {"trophy": 1, "collected": 1}


def test_guide_loader_tried_once_per_target(tmp_path):
    a, logs, *_ = make_agent(tmp_path, [Target("go 1", "Letter Scrap #1", guide_urls=["https://www.ign.com/x"])])
    calls = []
    a.guide_loader = lambda urls: calls.append(urls) or None
    a.brain.decide = lambda *args: "decided"
    assert a._decide(b"j", "go 1", "t", []) == "decided"
    a._decide(b"j", "go 1", "t", [])
    assert len(calls) == 1


def test_recorded_targets_skipped_at_start(tmp_path):
    store = ProgressStore(tmp_path / "p.json")
    store.mark("Letter Scrap #1", how="incidental")
    a, logs, store, rec = make_agent(tmp_path, targets())
    assert a.target.name == "Letter Scrap #2"
    assert rec.counts() == {"already_collected": 1}
