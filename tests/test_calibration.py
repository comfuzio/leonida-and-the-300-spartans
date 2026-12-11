"""Calibration assistant: colour sampling, per-game overrides and the dialog's point-and-click logic."""

import os

import numpy as np

from calibration import CustomColor, HudOverrides, check, frame_to_box, normalize_box, sample_color
from profiles import GAME_PROFILES
from test_pc_games import _frame_with_route
from vision_gps import GpsTracker


def _line_point(game, roi=None, center=None, frame_size=(1024, 576)):
    """A pixel on the first (vertical) segment of the test route."""
    roi, center = roi or game.minimap_roi, center or game.minimap_center
    w, h = frame_size
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    return x0 + int(center[0] * (x1 - x0)), y0 + int(center[1] * (y1 - y0)) - 12


def _sampled(game, frame, name="sampled 1"):
    ranges, rgb = sample_color(frame, *_line_point(game))
    return HudOverrides(custom=[CustomColor(name, ranges, rgb)])


def test_white_waypoint_route_is_tracked_after_sampling_it():
    game = GAME_PROFILES["cyberpunk_2077"]
    frame = _frame_with_route(game.minimap_roi, game.minimap_center, (235, 235, 235), turn_right=False)
    assert not GpsTracker(game.vision()[0]).analyze(frame).found  # white is not a profile colour
    hud = _sampled(game, frame)
    (lo, hi), = hud.custom[0].ranges
    assert hi[1] <= 90 and lo[2] >= 120  # low saturation, bright
    reading = GpsTracker(game.vision(hud=hud)[0]).analyze(frame)
    assert reading.found and reading.color == "sampled 1" and reading.error < -0.1
    # the grey map background must not match the white range
    blank = _frame_with_route(game.minimap_roi, game.minimap_center, (45, 45, 45))
    assert not GpsTracker(game.vision(hud=hud)[0]).analyze(blank).found


def test_red_route_wraps_the_hue_circle():
    game = GAME_PROFILES["gta_v_enhanced"]
    frame = _frame_with_route(game.minimap_roi, game.minimap_center, (30, 30, 225))
    hud = _sampled(game, frame)
    assert len(hud.custom[0].ranges) == 2  # H near 0 and near 179
    ranges = game.vision(hud=hud)[0].hsv_ranges
    assert {"sampled 1", "sampled 1~1"} <= set(ranges)
    reading = GpsTracker(game.vision(hud=hud)[0]).analyze(frame)
    assert reading.found and reading.color == "sampled 1" and reading.error > 0.1


def test_sampled_colour_alone_when_built_ins_are_switched_off():
    game = GAME_PROFILES["gta_vi"]
    green = _frame_with_route(game.minimap_roi, game.minimap_center, (60, 200, 60))
    hud = _sampled(game, green)
    hud.colors = []
    cfg = game.vision(hud=hud)[0]
    assert set(cfg.hsv_ranges) == {"sampled 1"}
    assert GpsTracker(cfg).analyze(green).found
    teal = _frame_with_route(game.minimap_roi, game.minimap_center, (205, 200, 30))
    assert not GpsTracker(cfg).analyze(teal).found  # teal switched off
    # nothing at all selected: no crash, nothing found
    assert not GpsTracker(game.vision(hud=HudOverrides(colors=[]))[0]).analyze(teal).found


def test_arrow_position_and_look_ahead_override_the_profile():
    game = GAME_PROFILES["gta_v_enhanced"]
    roi = game.minimap_roi
    px = ((roi[0] + 0.25 * (roi[2] - roi[0])) * 1024, (roi[1] + 0.8 * (roi[3] - roi[1])) * 576)
    center = frame_to_box(*px, (1024, 576), roi)
    assert abs(center[0] - 0.25) < 0.01 and abs(center[1] - 0.8) < 0.01
    cfg = game.vision(hud=HudOverrides(center=center, outer=0.7))[0]
    assert cfg.center == center and cfg.outer_radius == 0.7
    assert set(cfg.hsv_ranges) == {"purple", "yellow"}  # colours untouched
    # route drawn from the new arrow position is found only with the override
    frame = _frame_with_route(roi, center, (200, 60, 160))
    assert GpsTracker(cfg).analyze(frame).error > 0.1
    assert frame_to_box(0, 0, (1024, 576), roi) == (0.0, 0.0)  # clamped into the box


def test_overrides_round_trip_and_reject_junk():
    hud = HudOverrides(center=(0.4, 0.7), outer=1.2, colors=["teal"],
                       custom=[CustomColor("sampled 1", [((10, 50, 60), (20, 255, 255))], (200, 120, 30))])
    back = HudOverrides.from_json(hud.to_json())
    assert back == hud and not back.empty
    assert HudOverrides.from_json("").empty and HudOverrides.from_json("not json").empty
    assert HudOverrides.from_json("[1, 2]").empty
    odd = HudOverrides.from_json('{"center": [2, -1], "outer": 9, "colors": ["teal", "rainbow"], '
                                 '"custom": [{"name": "x", "ranges": []}]}')
    assert odd.center == (1.0, 0.0) and odd.outer == 2.0 and odd.custom == []
    assert set(odd.hsv_ranges(("purple",))) == {"teal"}  # unknown colour names are ignored when used
    assert hud.next_custom_name() == "sampled 2"


def test_dragged_box_is_ordered_and_must_not_be_tiny():
    assert normalize_box(0.3, 0.9, 0.1, 0.7) == (0.1, 0.7, 0.3, 0.9)
    assert normalize_box(0.1, 0.1, 0.105, 0.5) is None
    assert normalize_box(-0.2, 0.5, 0.2, 1.4) == (0.0, 0.5, 0.2, 1.0)


def test_check_explains_the_result():
    game = GAME_PROFILES["gta_v_enhanced"]
    frame = _frame_with_route(game.minimap_roi, game.minimap_center, (200, 60, 160))
    ok = check(frame, game.vision()[0])
    assert ok.ok and "purple" in ok.message and "right" in ok.message
    miss = check(np.full((576, 1024, 3), 30, np.uint8), game.vision()[0])
    assert not miss.ok and "waypoint" in miss.message


def test_dialog_point_and_click(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from calibrate_dialog import MODE_ARROW, MODE_COLOR, CalibrationDialog

    app = QApplication.instance() or QApplication([])
    game = GAME_PROFILES["cyberpunk_2077"]
    frame = _frame_with_route(game.minimap_roi, game.minimap_center, (235, 235, 235))
    dlg = CalibrationDialog(game, frame, game.minimap_roi, HudOverrides())
    assert "No route" in dlg.status.text()
    # drag a new box (frame pixels on the main canvas)
    dlg._press(dlg.canvas, 860, 15)
    dlg._move(dlg.canvas, 1010, 170)
    dlg._release(dlg.canvas, 1010, 170)
    assert dlg.roi == normalize_box(860 / 1024, 15 / 576, 1010 / 1024, 170 / 576)
    dlg._reset()
    assert dlg.roi == game.minimap_roi and dlg.hud.empty
    # sample the white route: found
    dlg._set_mode(MODE_COLOR)
    dlg._press(dlg.canvas, *_line_point(game))
    assert [c.name for c in dlg.hud.custom] == ["sampled 1"] and "Route found" in dlg.status.text()
    # set the arrow
    dlg._set_mode(MODE_ARROW)
    dlg._press(dlg.canvas, *_line_point(game))
    assert dlg.hud.center is not None and dlg.hud.center[1] < game.minimap_center[1]
    dlg._remove_custom("sampled 1")
    assert dlg.hud.custom == []
    dlg.reject()
    app.processEvents()
