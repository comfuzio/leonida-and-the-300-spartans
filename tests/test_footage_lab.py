import json
from types import SimpleNamespace as NS

import lab
from claude_brain import BrainResult, Decision
from footage import FootageRecorder, Label, Recording, list_recordings, split_list

BASE = dict(observation="o", reasoning="r", action="follow_gps", button="none", hold_seconds=1, speed=0.5,
            stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5, progress_note="n", target_status="working", pickups_seen=[],
            trophies_seen=[], needs_seen=[], hazards_seen=[])


def dec(**kw) -> Decision:
    return Decision(**{**BASE, **kw})


def make_recording(tmp_path) -> Recording:
    r = FootageRecorder({"provider": "claude", "model": "claude-sonnet-5-5", "effort": "low", "rules": "RULES",
                         "objective": "Collect Letter Scrap #7"}, root=tmp_path)
    decisions = [dec(), dec(action="interact", button="A", target_status="collected_now",
                            pickups_seen=["Letter Scrap #7"]), dec(action="wait", trophies_seen=["Paper Trail"])]
    for i, d in enumerate(decisions):
        r.record(b"\xff\xd8jpeg%d" % i, "Collect Letter Scrap #7", "GUIDE TEXT" if i else "", f"tele {i}",
                 [f"note {i}"], BrainResult(d, 1.0, 0.01, 2500, 300, "claude-sonnet-5-5"), target="Letter Scrap #7")
    assert r.count == 3
    return Recording.load(r.folder)


def test_recording_roundtrip_and_labels(tmp_path):
    rec = make_recording(tmp_path)
    assert list_recordings(tmp_path) == [rec.folder]
    assert [s.id for s in rec.samples] == [1, 2, 3]
    s2 = rec.sample(2)
    assert rec.frame_bytes(s2) == b"\xff\xd8jpeg1" and rec.guide_text(s2) == "GUIDE TEXT"
    assert rec.guide_text(rec.sample(1)) == ""
    assert len(list((rec.folder / "guides").iterdir())) == 1  # same excerpt stored once
    rec.set_label(2, Label(actions=["interact"], target_status="collected_now", pickups=["Letter Scrap 7"]))
    rec.set_label(3, Label(pickups=[], trophies=["Paper Trail"]))
    rec.set_label(1, Label())  # empty label = remove
    again = Recording.load(rec.folder)
    assert set(again.labels) == {2, 3} and again.labels[3].pickups == []
    assert split_list("Letter Scrap #7, Paper Trail; x") == ["Letter Scrap #7", "Paper Trail", "x"]


def test_truncated_line_is_skipped(tmp_path):
    rec = make_recording(tmp_path)
    with open(rec.folder / "samples.jsonl", "a", encoding="utf-8") as f:
        f.write('{"id": 4, "frame": "000004.jpg", "obj')
    assert len(Recording.load(rec.folder).samples) == 3


def test_replay_score_and_report(tmp_path):
    rec = make_recording(tmp_path)
    rec.set_label(2, Label(actions=["interact"], target_status="collected_now", pickups=["Letter Scrap #7"]))
    rec.set_label(3, Label(pickups=[], trophies=["Paper Trail"]))
    seen = []

    def decide(jpeg, objective, guide, telemetry, history):
        seen.append((jpeg, guide, telemetry, history))
        if telemetry == "tele 1":  # misses the pickup and invents another one
            return BrainResult(dec(action="sprint", pickups_seen=["Letter Scrap #9"]), 0.5, 0.001, 2000, 200, "m")
        if telemetry == "tele 2":
            return BrainResult(None, 0.5, 0.0, 0, 0, "m", "No parsable decision")
        return BrainResult(dec(), 0.5, 0.001, 2000, 200, "m")

    brain = NS(model="gpt-6-luna", effort="low", currency="$", decide=decide)
    run = lab.replay(rec, brain, "openai", workers=2)
    assert len(seen) == 3 and (b"\xff\xd8jpeg1", "GUIDE TEXT", "tele 1", ["note 1"]) in seen
    sc = lab.score(rec, run, lab.recorded_run(rec))
    assert (sc.frames, sc.valid) == (3, 2)
    assert (sc.action_n, sc.action_ok, sc.status_ok) == (1, 0, 0)
    assert (sc.pick_tp, sc.pick_fp, sc.pick_fn) == (0, 1, 1)
    assert sc.agree_n == 2 and sc.agree == 1

    orig = lab.score(rec, lab.recorded_run(rec))
    assert orig.action_ok == 1 and orig.pick_tp == 1 and orig.troph_tp == 1

    runs = lab.load_runs(rec)
    assert [r.provider for r in runs] == ["claude", "openai"] and len(runs[1].results) == 3
    page = lab.write_report(rec, runs).read_text(encoding="utf-8")
    assert "openai / gpt-6-luna" in page and "Letter Scrap #9" in page and "frames/000002.jpg" in page


def test_estimate_replay(tmp_path):
    rec = make_recording(tmp_path)
    est = lab.estimate_replay(rec, "openai", "gpt-6-luna")
    assert abs(est - 3 * (2500 * 0.10 + 300 * 0.50) / 1e6) < 1e-12
    assert lab.estimate_replay(rec, "custom", "x") is None


def test_agent_records_each_planner_call(tmp_path):
    from agent import Agent, AgentConfig, Callbacks
    from test_agent_targets import FakePad

    rec = FootageRecorder({"provider": "claude", "model": "m"}, root=tmp_path)
    brain = NS(usage=NS(calls=0, cost_usd=0.0), model="m",
               decide=lambda *a: BrainResult(dec(), 0.1, 0.0, 1, 1, "m"))
    a = Agent(AgentConfig(objective="obj"), FakePad(), brain, None, Callbacks(), footage=rec)
    a._decide(b"jpg", "obj", "tele", ["h"])
    line = json.loads((rec.folder / "samples.jsonl").read_text(encoding="utf-8"))
    assert line["telemetry"] == "tele" and line["decision"]["action"] == "follow_gps"


def test_hazard_scoring(tmp_path):
    rec = make_recording(tmp_path)
    rec.set_label(1, Label(hazards=["vehicle", "pedestrian"]))
    rec.set_label(2, Label(hazards=[]))
    rec.set_label(3, Label(hazards=["animal"]))

    def decide(jpeg, objective, guide, telemetry, history):
        seen = {"tele 0": ["vehicle"], "tele 1": [], "tele 2": ["animal", "other"]}[telemetry]
        return BrainResult(dec(hazards_seen=seen), 0.1, 0.0, 1, 1, "m")

    run = lab.replay(rec, NS(model="m", effort="low", currency="$", decide=decide), "openai", workers=1)
    sc = lab.score(rec, run)
    assert (sc.hazard_n, sc.hazard_exact) == (3, 1)  # only frame 2 (clear path) matches exactly
    assert (sc.hazard_tp, sc.hazard_fp, sc.hazard_fn) == (2, 1, 1)
    assert sc.row()["Hazards P/R"] == "67% / 67%"
    original = lab.score(rec, lab.recorded_run(rec))  # the recorded decisions reported no hazards
    assert (original.hazard_n, original.hazard_exact) == (3, 1)
    assert "hazards: vehicle, pedestrian" in lab.write_report(rec).read_text(encoding="utf-8")
