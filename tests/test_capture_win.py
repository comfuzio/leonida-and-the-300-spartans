"""The Windows side of the capture, with a pretended Windows Graphics Capture. No real window is captured."""

import sys

import numpy as np
import pytest

if sys.platform != "win32":
    pytest.skip("Windows only", allow_module_level=True)

from types import SimpleNamespace as NS

import capture
import capture_win as win


class Capture:
    """Stands in for windows_capture.WindowsCapture."""

    last = None

    def __init__(self, **options):
        self.options, self.events, self.stopped = options, {}, 0
        Capture.last = self

    def event(self, f):
        self.events[f.__name__] = f
        return f

    def start_free_threaded(self):
        return NS(stop=self._stop)

    def _stop(self):
        self.stopped += 1
        raise RuntimeError("already stopped")

    def send(self, w, h, value=100):
        picture = np.zeros((h, w, 4), np.uint8)
        picture[..., :3] = value
        self.events["on_frame_arrived"](NS(frame_buffer=picture), None)


@pytest.fixture
def stream(monkeypatch):
    monkeypatch.setattr(win, "_WGC", Capture)
    s = win.open_stream(1, 1280, capture.crop_frac, capture.resize_max_width, 1e6)
    s.send = Capture.last.send
    return s


def test_the_newest_picture_is_kept_and_made_smaller(stream):
    assert stream.latest() is None
    stream.send(1920, 1080, 10)
    stream.send(1920, 1080, 20)
    assert stream.latest().shape == (720, 1280, 3) and stream.latest()[0, 0, 0] == 20 and stream.frame_t > 0


def test_the_middle_is_kept_as_sharp_as_it_came():
    f = np.random.default_rng(1).integers(0, 255, (1080, 1920, 3), np.uint8)
    small = capture.resize_max_width(f)
    assert small.shape == (576, 1024, 3) and np.array_equal(small.detail, capture.part(f, *capture.DETAIL))
    assert small.copy().detail is None and small[:100].detail is None  # it would no longer belong to it
    wide = np.zeros((1080, 2580, 3), np.uint8)
    wide[:, 330:-330] = f  # an ultrawide game: the same place in its middle
    assert np.array_equal(capture.resize_max_width(wide).detail, small.detail)
    assert getattr(capture.resize_max_width(f[:576, :1024]), "detail", None) is None


def test_another_size_forgets_the_video_area(stream):
    stream.auto_crop = True
    stream.send(1000, 600)
    stream.crop = (0.25, 0.25, 0.75, 0.75)
    stream.send(1000, 600)
    assert stream.latest().shape == (300, 500, 3)
    stream.send(1200, 700)
    assert stream.latest().shape == (700, 1200, 3) and stream.crop is None  # the whole window, to look again


def test_a_fixed_area_stays(stream):
    stream.crop = (0.0, 0.0, 0.5, 1.0)
    stream.send(1000, 600)
    stream.send(800, 600)
    assert stream.latest().shape == (600, 400, 3) and stream.crop == (0.0, 0.0, 0.5, 1.0)


def test_a_bad_picture_is_left_out_and_said_once(stream, caplog):
    stream.send(1000, 600)
    for _ in range(3):
        stream.send(0, 0)
    assert stream.latest().shape == (600, 1000, 3) and len(caplog.records) == 1
    stream.send(500, 300)
    assert stream.latest().shape == (300, 500, 3)


def test_closing(stream):
    Capture.last.events["on_closed"]()
    assert stream.closed
    stream.stop()  # stopping twice is no error
    assert Capture.last.stopped == 1


def test_without_the_library_there_is_no_stream(monkeypatch):
    monkeypatch.setattr(win, "_WGC", None)
    assert win.open_stream(1, 1280, None, None) is None


def test_a_window_that_does_not_exist():
    assert not win.window_alive(0) and win.client_rect_on_screen(0) is None and win.client_crop(0) is None
    assert win.window_process(0)[1] == "" and not win.focus_window(0)
    assert all(isinstance(h, int) and t for h, t in win.list_windows())
