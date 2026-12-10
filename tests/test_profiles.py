import unittest

from profiles import (
    DEFAULT_GAME,
    DEFAULT_PLATFORM,
    GAME_PROFILES,
    PLATFORM_PROFILES,
    window_titles_for,
)


class ProfileSeparationTests(unittest.TestCase):
    def test_default_pair_preserves_playstation_capture_windows(self):
        self.assertEqual(DEFAULT_PLATFORM, "playstation")
        self.assertEqual(DEFAULT_GAME, "gta_vi")
        self.assertEqual(
            window_titles_for(DEFAULT_PLATFORM, DEFAULT_GAME),
            PLATFORM_PROFILES[DEFAULT_PLATFORM].viewer_window_titles,
        )

    def test_pc_window_matches_come_from_selected_game(self):
        self.assertEqual(
            window_titles_for("pc", "gta_vi"),
            GAME_PROFILES["gta_vi"].window_titles,
        )

    def test_console_viewer_matches_are_independent_of_game(self):
        self.assertEqual(
            window_titles_for("playstation", "gta_vi"),
            window_titles_for("playstation", "missing-game"),
        )

    def test_unknown_platform_falls_back_to_default(self):
        self.assertEqual(
            window_titles_for("missing-platform", "gta_vi"),
            PLATFORM_PROFILES[DEFAULT_PLATFORM].viewer_window_titles,
        )


if __name__ == "__main__":
    unittest.main()
