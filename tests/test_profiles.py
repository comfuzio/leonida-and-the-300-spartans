"""Platform/game profile separation (from PR #4) on top of the per-OS defaults."""

import sys

from capture import DEFAULT_WINDOW_TITLES
from claude_brain import system_rules
from controller import PAD_TYPES, pad_choices
from profiles import (DEFAULT_GAME, DEFAULT_PLATFORM, GAME_PROFILES, PLATFORM_PROFILES, game_profile,
                      platform_profile, window_titles_for)


def test_default_pair_uses_the_console_viewer_windows():
    assert (DEFAULT_PLATFORM, DEFAULT_GAME) == ("playstation", "gta_vi")
    assert window_titles_for(DEFAULT_PLATFORM, DEFAULT_GAME) == PLATFORM_PROFILES["playstation"].viewer_window_titles
    assert PLATFORM_PROFILES["playstation"].viewer_window_titles == DEFAULT_WINDOW_TITLES  # per OS


def test_pc_window_matches_come_from_the_selected_game():
    assert window_titles_for("pc", "gta_vi") == GAME_PROFILES["gta_vi"].window_titles


def test_console_windows_do_not_depend_on_the_game():
    assert window_titles_for("playstation", "gta_vi") == window_titles_for("playstation", "missing-game")


def test_unknown_keys_fall_back_to_defaults():
    assert platform_profile("missing").key == DEFAULT_PLATFORM and platform_profile(None).key == DEFAULT_PLATFORM
    assert game_profile("missing").key == DEFAULT_GAME
    assert window_titles_for("missing", "gta_vi") == PLATFORM_PROFILES[DEFAULT_PLATFORM].viewer_window_titles


def test_per_os_controller_default():
    pad = PLATFORM_PROFILES["playstation"].pad_type
    win = sys.platform == "win32"
    assert pad == ("viiper:dualsense" if win else "xbox")  # VIIPER vs the kernel's uinput
    assert PLATFORM_PROFILES["pc"].pad_type == ("viiper:xbox" if win else "xbox")


def test_viiper_first_and_the_older_drivers_still_there():
    for platform in ("win32", "linux"):
        kinds = [kind for _, kind in pad_choices(platform)]
        assert sorted(kinds) == sorted(PAD_TYPES)  # nobody's saved choice disappears
    win = pad_choices("win32")
    assert win[0][1] == "viiper:dualsense"
    assert all("older driver" in label for label, kind in win if not kind.startswith("viiper:"))
    linux = pad_choices("linux")
    assert linux[0][1] == "xbox" and not any("ViGEmBus" in label for label, _ in linux)


def test_game_reaches_the_ai_prompt():
    game = GAME_PROFILES["gta_vi"]
    rules = system_rules(PLATFORM_PROFILES["pc"].button_legend, game.open_map, game.autodrive_combo,
                         game_name=game.name, game_context=game.prompt_context)
    assert "playing Grand Theft Auto VI" in rules and "minimap" in rules and "BACK=View" in rules
    assert game.search_name == "GTA VI"


def test_gta_vi_ai_knows_how_to_get_around_without_stealing_cars():
    ctx = GAME_PROFILES["gta_vi"].ai_context()
    for word in ("Never take someone else's vehicle", "RydeMe", "DPAD_UP", "press Y again", "STAFF MEMBER"):
        assert word in ctx
    assert all("RydeMe" not in g.ai_context() for k, g in GAME_PROFILES.items() if k != "gta_vi")


def test_gta_vi_ai_knows_reading_doors_and_training():
    ctx = GAME_PROFILES["gta_vi"].ai_context()
    assert all(w in ctx for w in ("Show Text", "Examine", "Fitness app", "padlock"))


def test_gta_vi_ai_knows_its_way_around_the_house():
    ctx = GAME_PROFILES["gta_vi"].ai_context()
    for word in ("Your Bedroom", "own side of the bed", "Dress", "Call my vehicle", "overeating", "marked zone", "time to recover"):
        assert word in ctx


def test_playstation_cross_is_not_mistaken_for_the_x_button():
    legend = PLATFORM_PROFILES["playstation"].button_legend
    assert "looks like an X) is button A" in legend and "button X is the square" in legend


def test_old_rules_call_still_works():
    assert "open-world driving/action game" in system_rules("legend", "BACK", "B")  # old 3-argument call
