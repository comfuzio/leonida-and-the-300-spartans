"""The training tools of the HUD model (tools/model): drawn pictures, labels and the check. No training framework
needed, except for the last test, which is skipped without PyTorch."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools" / "model"))

import check  # noqa: E402
import generate  # noqa: E402
import hud  # noqa: E402
import label  # noqa: E402
from claude_brain import BrainResult  # noqa: E402
from footage import FootageRecorder, Label, Recording  # noqa: E402
from hud import Box  # noqa: E402

HEART = Box("heart", 1.0, 0.4, 0.3, 0.42, 0.34)


def _recording(tmp_path, pictures):
    r = FootageRecorder({"provider": "claude", "model": "m"}, root=tmp_path)
    for p in pictures:
        r.record(cv2.imencode(".jpg", p)[1].tobytes(), "o", "", "t", [], BrainResult(None, 0, 0, 0, 0, "m", "x"))
    return r.folder


def test_the_same_number_is_the_same_picture():
    (a, la), (b, lb), (c, _) = generate.picture(5), generate.picture(5), generate.picture(6)
    assert np.array_equal(a, b) and la == lb and not np.array_equal(a, c)
    assert a.shape == (576, 1024, 3) and a.dtype == np.uint8


def test_labels_lie_inside_and_every_kind_comes_up():
    seen, empty = set(), 0
    for seed in range(60):
        labels = generate.picture(seed, worn=False)[1]
        empty += not labels
        for b in labels:
            seen.add(b.kind)
            assert 0 <= b.x0 < b.x1 <= 1 and 0 <= b.y0 < b.y1 <= 1
    assert seen == set(hud.KINDS) and empty


@pytest.mark.parametrize("kind", [k for k in hud.KINDS if k != "star"])
def test_the_box_is_where_the_element_is_drawn(kind):
    for seed in range(12):
        rng = np.random.default_rng(seed)
        ink, inside = generate.element(rng, kind, seed % 2 == 0, rng.uniform(7.5, 15))
        frame = np.zeros((700, 700, 3), np.uint8)
        covered = np.array(ink.onto(frame, 20, 30))
        outer = np.array(inside[0][1]) + (20, 30, 20, 30)  # a prompt comes before its button
        assert inside[0][0] == kind and np.abs(covered - outer).max() <= 2.1


def test_only_lit_stars_are_labelled():
    numbers = set()
    for seed in range(20):
        ink, inside = generate.stars(np.random.default_rng(seed), 10)
        numbers.add(len(inside))
        for _, (x0, y0, x1, y1) in inside:  # its middle is filled
            assert ink.cover[int((y0 + y1) / 2 * generate.S), int((x0 + x1) / 2 * generate.S)] == 255
    assert 0 in numbers and len(numbers) > 3


def test_the_models_numbers_give_the_boxes_back():
    missed = total = 0
    for seed in range(40):
        truth = generate.picture(seed, worn=False)[1]
        answer, care, near = hud.encode(truth)
        assert care[answer[:hud.N] == 1].all() and near.sum() >= bool(truth)
        counts = {}
        hud.compare(hud.decode(answer), truth, counts)
        assert not any(c.wrong for c in counts.values())
        missed += sum(c.missed for c in counts.values())
        total += len(truth)
    assert total > 100 and missed <= total * 0.01


def test_the_same_thing_is_reported_once():
    answer = hud.encode([HEART])[0]
    y, x = np.argwhere(answer[hud.KINDS.index("heart")] == 1)[0]
    answer[hud.KINDS.index("heart"), y, x + 1] = 0.8  # the cell beside it sees it too
    found = hud.decode(answer)
    assert [b.kind for b in found] == ["heart"] and found[0].score == 1
    assert hud.decode(np.zeros_like(answer)) == []


def test_real_recordings_are_labelled_beside_the_labs_labels(tmp_path):
    folder = _recording(tmp_path, [generate.picture(i)[0] for i in range(3)])
    hud.save_labels(folder, {2: [HEART], 3: []})
    Recording.load(folder).set_label(1, Label(actions=["wait"]))  # the Lab writes its own file
    assert hud.load_labels(folder) == {2: [HEART], 3: []} and set(Recording.load(folder).labels) == {1}
    pictures = list(check.recorded([folder]))
    assert [boxes for _, boxes in pictures] == [[HEART], []]  # picture 1 is not labelled: not used
    assert pictures[0][0].shape == (576, 1024, 3)


@pytest.mark.parametrize("item", [{"kind": "hart", "box": [0.1, 0.1, 0.2, 0.2]}, {"kind": "heart", "box": [0.2, 0.1, 0.1, 0.2]},
                                  {"kind": "heart", "box": [10, 10, 20, 20]}])
def test_wrong_labels_are_refused(tmp_path, item):
    (tmp_path / hud.LABEL_FILE).write_text(json.dumps({"1": [item]}), encoding="utf-8")
    with pytest.raises(ValueError, match="picture 1"):
        hud.load_labels(tmp_path)


def test_drawn_pictures_can_be_written_but_never_over_a_recording(tmp_path):
    generate.write(tmp_path / "drawn", 2, first=7)
    assert list(hud.load_labels(tmp_path / "drawn")) == [1, 2]
    assert hud.read_frame(tmp_path / "drawn", 2).shape == (576, 1024, 3)
    with pytest.raises(SystemExit):
        generate.write(tmp_path / "drawn", 1)
    with pytest.raises(SystemExit):
        generate.write(_recording(tmp_path, []), 1)


def test_counting():
    far = HEART._replace(x0=0.8, x1=0.82)
    star = Box("star", 1.0, 0.1, 0.1, 0.12, 0.14)
    shows = {0: [HEART, star], 1: [], 2: [far]}
    says = {0: [HEART, HEART._replace(score=0.5), star._replace(kind="padlock")], 1: [star], 2: [far]}

    def reader(frame, threshold):
        return says[frame]

    counts, times, ghosts = check.check(reader, shows.items())
    assert len(times) == 3 and ghosts == 1
    assert counts["heart"] == hud.Count(right=2, wrong=1, missed=0)
    assert counts["star"] == hud.Count(0, 1, 1) and counts["padlock"] == hud.Count(0, 1, 0)
    assert counts["heart"].precision == pytest.approx(2 / 3) and counts["heart"].recall == 1
    assert counts["padlock"].recall is None
    last = check.table(counts).splitlines()[-1].split()
    assert last == ["all", "3", "2", "3", "40%", "67%"]


def test_a_model_is_not_checked_on_what_it_learnt_from(tmp_path, capsys):
    folder = _recording(tmp_path, [])
    model = tmp_path / "m.onnx"
    model.with_suffix(".json").write_text(json.dumps({"recordings": [folder.name]}), encoding="utf-8")
    assert check.main([str(model), "--recording", str(folder)]) == 1
    assert "has not seen" in capsys.readouterr().out


def test_marking_by_hand(tmp_path, monkeypatch):
    folder = _recording(tmp_path, [np.zeros((576, 1024, 3), np.uint8)] * 4)
    # picture 1: a heart, and a second box taken back; 2: nothing there; 3: left out; 4: stopped
    script = iter([("h", (150, 150, 180, 180)), ("s", (300, 300, 330, 330)), ("u", None), ("\r", None), ("\r", None),
                   ("n", None), ("\x1b", None)])
    mouse = {}

    def wait(_):
        key, drag = next(script)
        if drag:
            mouse["on"].__self__.kind = label.KEYS[key]
            mouse["on"](cv2.EVENT_LBUTTONDOWN, *drag[:2])
            mouse["on"](cv2.EVENT_LBUTTONUP, *drag[2:])
        return ord(key)

    window = dict(namedWindow=lambda *a: None, setMouseCallback=lambda w, f: mouse.update(on=f), waitKey=wait,
                  setWindowTitle=lambda *a: None, imshow=lambda *a: None, destroyAllWindows=lambda: None,
                  getWindowProperty=lambda *a: 1)
    for name, f in window.items():
        monkeypatch.setattr(cv2, name, f)
    assert label.label(folder) == 2
    labels = hud.load_labels(folder)
    assert set(labels) == {1, 2} and labels[2] == []
    (b,) = labels[1]
    assert b.kind == "heart" and b[2:] == pytest.approx((150 / 1536, 150 / 864, 180 / 1536, 180 / 864), abs=1e-4)


def test_the_app_does_not_need_the_training_tools():
    needs = (ROOT / "requirements.txt").read_text(encoding="utf-8") + (ROOT / "requirements-dev.txt").read_text(encoding="utf-8")
    assert "torch" not in needs and "onnx" not in needs


def test_export_is_read_by_opencv(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnxscript")
    import train
    path = tmp_path / "m.onnx"
    train.export(train.HudNet(), path)  # stops by itself if OpenCV's numbers differ
    assert path.stat().st_size < 4e6
    assert hud.HudReader(path)(generate.picture(1)[0]) == []  # not trained: reports nothing
