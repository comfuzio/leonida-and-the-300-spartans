"""Local PC games: per-game HUD vision (GTA V Enhanced, Cyberpunk 2077) and games without autodrive."""

import cv2
import numpy as np

from claude_brain import system_rules
from profiles import GAME_PROFILES, PLATFORM_PROFILES, window_titles_for
from test_agent_targets import decision, feed, make_agent
from vision_gps import CompassTracker, GpsTracker, color_ranges


def _frame_with_route(roi, center, bgr, turn_right=True):
    """A dark 16:9 frame with a coloured route leaving the player arrow inside the minimap box."""
    w, h = 1024, 576
    img = np.full((h, w, 3), 30, np.uint8)
    x0, y0, x1, y1 = int(roi[0] * w), int(roi[1] * h), int(roi[2] * w), int(roi[3] * h)
    cv2.rectangle(img, (x0, y0), (x1, y1), (45, 45, 45), -1)
    cx, cy = x0 + int(center[0] * (x1 - x0)), y0 + int(center[1] * (y1 - y0))
    dx = 1 if turn_right else -1
    pts = np.array([(cx, cy), (cx, cy - 20), (cx + dx * 35, cy - 40)], np.int32)
    cv2.polylines(img, [pts], False, bgr, 5)
    return img


def test_gta_v_purple_route_is_tracked_in_its_radar():
    game = GAME_PROFILES["gta_v_enhanced"]
    minimap, compass = game.vision()
    frame = _frame_with_route(game.minimap_roi, game.minimap_center, (200, 60, 160))  # purple (BGR)
    reading = GpsTracker(minimap).analyze(frame)
    assert reading.found and reading.color == "purple" and reading.error > 0.1  # route bends right
    assert not compass.enabled and not CompassTracker(compass).analyze(frame).found
    # GTA VI's teal is not a GTA V route colour
    teal = _frame_with_route(game.minimap_roi, game.minimap_center, (205, 200, 30))
    assert not GpsTracker(minimap).analyze(teal).found


def test_cyberpunk_yellow_quest_route_in_the_top_right_minimap():
    game = GAME_PROFILES["cyberpunk_2077"]
    minimap, _ = game.vision()
    frame = _frame_with_route(game.minimap_roi, game.minimap_center, (40, 220, 240), turn_right=False)
    reading = GpsTracker(minimap).analyze(frame)
    assert reading.found and reading.color == "yellow" and reading.error < -0.1  # bends left
    # nothing is tracked where GTA's minimap would be
    gta_box = _frame_with_route(GAME_PROFILES["gta_v_enhanced"].minimap_roi, (0.5, 0.62), (40, 220, 240))
    assert not GpsTracker(minimap).analyze(gta_box).found


def test_minimap_box_override_and_colour_names():
    game = GAME_PROFILES["gta_v_enhanced"]
    minimap, _ = game.vision((0.1, 0.1, 0.3, 0.3))
    assert minimap.roi == (0.1, 0.1, 0.3, 0.3) and set(minimap.hsv_ranges) == {"purple", "yellow"}
    assert set(color_ranges(("teal", "nonsense"))) == {"teal"}


def test_pc_games_capture_their_own_window_and_tell_the_ai():
    for key in ("gta_v_enhanced", "cyberpunk_2077"):
        game = GAME_PROFILES[key]
        assert game.platforms == ("pc",) and not game.calibrated and not game.has_autodrive
        assert window_titles_for("pc", key) == game.window_titles
        ctx = game.ai_context()
        assert "no autodrive" in ctx and "no compass bar" in ctx
        rules = system_rules(PLATFORM_PROFILES["pc"].button_legend, game.open_map, game.autodrive_combo,
                             game_name=game.name, game_context=ctx)
        assert game.name in rules and "never choose autodrive" in rules
    assert "Cyberpunk 2077" in GAME_PROFILES["cyberpunk_2077"].window_titles
    assert GAME_PROFILES["gta_vi"].has_autodrive and GAME_PROFILES["gta_vi"].vision()[1].enabled


def test_autodrive_is_replaced_in_games_without_it(tmp_path):
    a, logs, *_ = make_agent(tmp_path)
    a.cfg.autodrive_available = False
    feed(a, decision(action="autodrive"))
    assert a.action == "follow_gps" and not a._macro and "no autodrive" in " ".join(logs)
