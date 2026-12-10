from missions import MissionQueue, Target
from progress import ProgressStore, normalize
from reports import SessionRecorder, progress_report


def test_normalize_variants():
    assert normalize("Letter Scrap #12") == normalize("letter scrap no. 12") == normalize("Letter Scrap 12/50")
    assert normalize("Letter Scrap 1") != normalize("Letter Scrap 12")


def test_store_dedupes_and_persists(tmp_path):
    p = tmp_path / "progress.json"
    s = ProgressStore(p)
    _, new = s.mark("Letter Scrap #7", how="incidental")
    _, again = s.mark("letter scrap 7/50", how="incidental")
    assert new and not again
    s.mark("Scrap #9", status="not_found")
    s2 = ProgressStore(p)
    assert s2.is_done("Letter Scrap 7") and not s2.is_done("Scrap #9")
    assert s2.summary() == {"collectible": 1}


def test_queue_skips_recorded_items(tmp_path):
    s = ProgressStore(tmp_path / "p.json")
    s.mark("Letter Scrap #2", how="incidental")
    q = MissionQueue([Target("go to 1", "Letter Scrap #1"), Target("go to 2", "Letter Scrap #2"),
                      Target("go to 3", "Letter Scrap #3")])
    t, skipped = q.advance(s)
    assert t.name == "Letter Scrap #1" and not skipped
    q.finish_active("collected")
    t, skipped = q.advance(s)
    assert t.name == "Letter Scrap #3"
    assert [x.name for x in skipped] == ["Letter Scrap #2"] and skipped[0].status == "already_collected"
    assert q.match_pending("letter scrap 3") is t


def test_queue_json_roundtrip():
    q = MissionQueue([Target("a", "A", status="active"), Target("b", "B", status="collected")], title="T")
    q2 = MissionQueue.from_json(q.to_json())
    assert q2.title == "T" and [t.status for t in q2.targets] == ["pending", "collected"]
    assert MissionQueue.from_json("garbage").targets == []


def test_reports_written(tmp_path):
    s = ProgressStore(tmp_path / "p.json")
    s.mark("Letter Scrap #1")
    r = SessionRecorder(title="Letter <Scraps>", model="claude-sonnet-5-5", folder=tmp_path / "r")
    r.add("collected", "Letter Scrap #1", jpeg=b"\xff\xd8fakejpeg")
    r.add("incidental", "Letter Scrap #7", "noticed")
    r.add("trophy", "Paper Trail")
    r.add_guide("IGN guide", "https://www.ign.com/x")
    path = r.write(s)
    html = path.read_text(encoding="utf-8")
    assert "Letter &lt;Scraps&gt;" in html and "Paper Trail" in html and "001-collected.jpg" in html
    assert (tmp_path / "r" / "001-collected.jpg").exists()
    md = (tmp_path / "r" / "report.md").read_text(encoding="utf-8")
    assert "Picked up on the way" in md and "Trophies: 1" in md


def test_progress_report(tmp_path, monkeypatch):
    import reports
    monkeypatch.setattr(reports, "REPORTS_DIR", tmp_path)
    s = ProgressStore(tmp_path / "p.json")
    s.mark("Paper Trail", status="unlocked", kind="trophy")
    html = progress_report(s).read_text(encoding="utf-8")
    assert "Paper Trail" in html and "Timeline" not in html
