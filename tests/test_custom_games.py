"""Your own game profiles: save/load, export with calibration, import checks."""

import json
import os
from dataclasses import replace

import pytest

import custom_games as cg
from calibration import CustomColor, HudOverrides, sample_color
from profiles import GAME_PROFILES, GameProfile, all_games, game_profile, set_custom_games
from test_pc_games import _frame_with_route
from vision_gps import GpsTracker


def _game(**kw) -> GameProfile:
    base = dict(key="mafia", name="Mafia: Definitive Edition", window_titles=("Mafia",), open_map="BACK",
                autodrive_combo="DPAD_DOWN:1.2, START, B:1.2", prompt_context="Minimap bottom-left.",
                minimap_roi=(0.02, 0.75, 0.2, 0.97), minimap_center=(0.5, 0.55), minimap_outer=1.1,
                route_colors=("yellow",), has_compass=False, has_autodrive=False, calibrated=False,
                platforms=("pc",), custom=True)
    base.update(kw)
    return GameProfile(**base)


@pytest.fixture(autouse=True)
def _no_custom_games():
    yield
    set_custom_games({})


def test_save_load_delete_round_trip(tmp_path):
    game = _game()
    path = cg.save_game(game, tmp_path)
    assert path.name == "mafia.leonida-game.json"
    games, problems = cg.load_games(tmp_path)
    assert problems == [] and games["mafia"] == game
    assert cg.delete_game("mafia", tmp_path) and not path.exists()
    assert cg.load_games(tmp_path) == ({}, [])
    with pytest.raises(cg.ProfileError):
        cg.save_game(replace(game, key="gta_vi"), tmp_path)  # built-ins cannot be replaced


def test_registry_lists_custom_games_after_built_ins():
    set_custom_games({"mafia": _game(), "gta_vi": _game(key="gta_vi")})  # a built-in key is ignored
    keys = list(all_games())
    assert keys[: len(GAME_PROFILES)] == list(GAME_PROFILES) and keys[-1] == "mafia"
    assert game_profile("mafia").name.startswith("Mafia") and game_profile("gta_vi").calibrated
    assert game_profile("nope").key == "gta_vi"


def test_export_bakes_in_calibration_and_import_tracks_the_sampled_colour(tmp_path):
    game = _game()
    roi, center = (0.05, 0.7, 0.25, 0.95), (0.5, 0.6)
    frame = _frame_with_route(roi, center, (60, 200, 60))  # green: not a built-in colour
    w, h = 1024, 576
    x = int(roi[0] * w) + int(center[0] * (int(roi[2] * w) - int(roi[0] * w)))
    y = int(roi[1] * h) + int(center[1] * (int(roi[3] * h) - int(roi[1] * h))) - 12
    ranges, rgb = sample_color(frame, x, y)
    hud = HudOverrides(center=center, colors=[], custom=[CustomColor("green route", ranges, rgb)])
    path = cg.write_file(tmp_path / "m.leonida-game.json", game, roi, hud)
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["minimap_roi"] == list(roi) and data["route_colors"] == [] and data["calibrated"]
    imported = cg.read_file(path)
    assert imported.custom and imported.color_names == ("green route",)
    cfg = imported.vision()[0]
    assert GpsTracker(cfg).analyze(frame).found  # works with no further calibration
    # the colour can be switched off later like a built-in one
    assert set(imported.vision(hud=HudOverrides(colors=["yellow"]))[0].hsv_ranges) == {"yellow"}
    # exporting again keeps the game's own colour
    again = cg.profile_to_dict(imported)
    assert [c["name"] for c in again["extra_colors"]] == ["green route"]


def test_built_in_game_exports_and_imports_under_its_own_key(tmp_path):
    path = cg.write_file(tmp_path / "gta.json", GAME_PROFILES["gta_v_enhanced"])
    game = cg.import_key(cg.read_file(path))
    assert game.key == "gta_v_enhanced_custom" and game.custom and game.route_colors == ("purple", "yellow")


@pytest.mark.parametrize("change, message", [
    ({"format": "something"}, "not a Leonida game"),
    ({"version": 99}, "newer Leonida"),
    ({"name": ""}, "empty"),
    ({"open_map": "TURBO"}, "Unknown map button"),
    ({"has_autodrive": True, "autodrive_combo": "FLY"}, "Autodrive"),
    ({"minimap_roi": [0.5, 0.5, 0.1, 0.1]}, "reversed"),
    ({"minimap_roi": "big"}, "4 numbers"),
    ({"route_colors": [], "extra_colors": []}, "no route colour"),
    ({"prompt_context": "x" * 900}, "longer than"),
    ({"extra_colors": [{"name": "c", "ranges": [[[90, 0, 0], [10, 255, 255]]]}]}, "low end above"),
])
def test_import_rejects_bad_files(change, message):
    data = cg.profile_to_dict(_game())
    data.update(change)
    with pytest.raises(cg.ProfileError, match=message):
        cg.profile_from_dict(data)


def test_import_cleans_and_clamps(tmp_path):
    data = cg.profile_to_dict(_game())
    data.update(key="../../evil", window_titles=["A\x00B"] + [f"t{i}" for i in range(20)],
                minimap_center=[3, -1], minimap_outer=50, platforms=["xbox", "pc", "playstation"],
                route_colors=["yellow", "rainbow"], unknown_field="ignored",
                extra_colors=[{"name": "yellow", "ranges": [[[10, 400, -5], [20, 255, 255]]], "rgb": "bad"}])
    game = cg.profile_from_dict(data)
    assert game.key == "evil" and cg.game_path(game.key, tmp_path).parent == tmp_path
    assert game.window_titles[0] == "AB" and len(game.window_titles) == 8
    assert game.minimap_center == (1.0, 0.0) and game.minimap_outer == 2.0
    assert game.platforms == ("playstation", "pc") and game.route_colors == ("yellow",)
    name, ranges, rgb = game.extra_colors[0]
    assert name != "yellow" and ranges[0] == ((10, 255, 0), (20, 255, 255)) and rgb == (255, 255, 255)


def test_bad_and_huge_files_are_reported_not_loaded(tmp_path):
    (tmp_path / f"broken{cg.SUFFIX}").write_text("{nope", encoding="utf-8")
    (tmp_path / f"huge{cg.SUFFIX}").write_text(" " * (cg.MAX_FILE_BYTES + 1), encoding="utf-8")
    cg.save_game(_game(), tmp_path)
    games, problems = cg.load_games(tmp_path)
    assert list(games) == ["mafia"] and len(problems) == 2
    assert any("not valid JSON" in p for p in problems) and any("too large" in p for p in problems)


def test_keys():
    assert cg.make_key("Mafia: Definitive Edition") == "mafia_definitive_edition"
    assert cg.make_key("!!!") == "game"
    assert cg.unique_key("mafia", {"mafia", "mafia_2"}) == "mafia_3"


def test_game_editor_builds_a_new_game(monkeypatch):
    monkeypatch.setenv("QT_QPA_PLATFORM", os.environ.get("QT_QPA_PLATFORM", "offscreen"))
    from PySide6.QtWidgets import QApplication

    from game_editor import GameEditor

    app = QApplication.instance() or QApplication([])
    dlg = GameEditor(None, set(GAME_PROFILES) | {"mafia"})
    with pytest.raises(ValueError, match="name"):
        dlg.build()
    dlg.name.setText("Mafia")
    with pytest.raises(ValueError, match="window title"):
        dlg.build()
    dlg.titles.setText("Mafia, Mafia DE")
    dlg.has_autodrive.setChecked(True)
    dlg.combo.setText("NOPE")
    with pytest.raises(ValueError, match="Autodrive"):
        dlg.build()
    dlg.has_autodrive.setChecked(False)
    game = dlg.build()
    assert game.key == "mafia_2" and game.window_titles == ("Mafia", "Mafia DE") and game.custom
    assert not game.calibrated and game.platforms == ("pc",)
    # editing keeps the key and HUD values
    edit = GameEditor(_game(), set())
    edit.notes.setPlainText("New notes")
    changed = edit.build()
    assert changed.key == "mafia" and changed.minimap_roi == _game().minimap_roi
    assert changed.prompt_context == "New notes"
    dlg.reject()
    edit.reject()
    app.processEvents()
