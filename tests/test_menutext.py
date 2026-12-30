"""Reading a distance on the map: the quick way of comparing letters gives the same as OpenCV's own."""

import cv2
import numpy as np
import pytest

import menutext


def _by_opencv(g):
    return {c: np.max([np.nan_to_num(cv2.matchTemplate(g, p, cv2.TM_CCOEFF_NORMED, mask=mask), nan=0, posinf=0, neginf=0)
                       for p, mask in pics], axis=0) for c, pics in menutext._rimmed().items()}


@pytest.mark.parametrize("ground", ("noise", "soft", "plain", "words"))
def test_the_quick_comparison_is_the_same(ground):
    rng = np.random.default_rng(4)
    g = rng.integers(0, 255, (40, 130), np.uint8)
    if ground == "soft":
        g = cv2.GaussianBlur(g, (0, 0), 3)
    elif ground != "noise":
        g[:] = 90
    if ground == "words":
        for thick, light in ((4, 10), (1, 250)):
            cv2.putText(g, "1.25 mi", (30, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.5, light, thick, cv2.LINE_AA)
    g = cv2.resize(g, None, fx=2.4, fy=2.4, interpolation=cv2.INTER_CUBIC).astype(np.float32)
    want, got = _by_opencv(g), menutext._likeness(g)
    assert want.keys() == got.keys()
    for c in want:
        assert want[c].shape == got[c].shape
        apart = np.abs(want[c] - got[c])
        assert apart[np.maximum(want[c], got[c]) > 0.3].max(initial=0) < 0.003, c  # a letter counts from 0.45 on
        assert apart.max() < 0.15, c  # where there is hardly a trace of anything, the quick way calls that nothing
    if ground == "words":
        assert max(v.max() for v in got.values()) > 0.6


def test_a_picture_that_is_too_low_has_no_line():
    assert menutext.distance(np.zeros((6, 90, 3), np.uint8), 10) is None
