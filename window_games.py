"""The game, the platform and the player's own games in the window, and where things are in the picture. app.py puts the parts together."""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFileDialog, QMessageBox

import custom_games
import ui
from behaviours import BehaviourConfig
from calibration import HudOverrides
from profiles import (
    DEFAULT_GAME, PLATFORM_PROFILES, all_games, game_profile, platform_profile, set_custom_games, window_titles_for,
)


class GamesPart:
    @staticmethod
    def _parse_rect(text: str, name: str) -> tuple[float, float, float, float]:
        try:
            vals = tuple(float(v) for v in text.replace(";", ",").split(","))
        except ValueError:
            vals = ()
        if len(vals) != 4 or not all(0.0 <= v <= 1.0 for v in vals) or vals[0] >= vals[2] or vals[1] >= vals[3]:
            raise ValueError(f"{name} must be 4 fractions: x0, y0, x1, y1 with x0<x1, y0<y1")
        return vals  # type: ignore[return-value]

    def _parse_roi(self) -> tuple[float, float, float, float]:
        return self._parse_rect(self.roi.text(), "Minimap box")

    def _parse_video_area(self) -> tuple[float, float, float, float] | None:
        text = self.video_area.text().strip().lower()
        return None if text in ("", "auto") else self._parse_rect(text, "Video area")

    def _fill_characters(self, current: str | None = None) -> None:
        names = [c.name for c in BehaviourConfig.parse_characters(self.bh_chars.text())]
        keep = current if current is not None else self.bh_current.currentText()
        self.bh_current.blockSignals(True)
        self.bh_current.clear()
        self.bh_current.addItems(names)
        self.bh_current.setCurrentText(keep)
        self.bh_current.blockSignals(False)

    def _behaviour(self) -> BehaviourConfig:
        """The Behaviour tab as a config (also what is saved)."""
        cfg = BehaviourConfig(polite=self.bh_polite.isChecked(), greet_button=self.bh_greet.currentText(),
                              defuse=self.bh_defuse.isChecked(), fight_back=self.bh_fight.isChecked(),
                              characters=BehaviourConfig.parse_characters(self.bh_chars.text()),
                              current_character=self.bh_current.currentText().strip(),
                              auto_switch=self.bh_switch.isChecked())
        for key, (on, text, every) in self.bh_care.items():
            rule = cfg.care[key]
            rule.enabled, rule.every_min = on.isChecked(), every.value()
            rule.objective = text.text().strip() or rule.objective
        return cfg

    def _profile(self):
        """The selected platform profile (how video and input travel)."""
        return platform_profile(self.platform.currentData())

    def _game(self):
        """The selected game profile (window, controls and HUD notes)."""
        return game_profile(self.game.currentData())

    def _game_from_settings(self):
        return game_profile(self.settings.value("game", DEFAULT_GAME))

    def _saved_roi(self, game) -> str:
        """Minimap box for a game: what you tuned for it, else the profile's default."""
        saved = self.settings.value(f"roi/{game.key}", "") or (
            self.settings.value("roi_v2", "") if game.key == DEFAULT_GAME else "")
        return saved or ", ".join(f"{v:g}" for v in game.minimap_roi)

    def _hud(self, game=None) -> HudOverrides:
        """What you calibrated for a game (arrow position, look-ahead, route colours)."""
        game = game or self._game()
        return HudOverrides.from_json(self.settings.value(f"hud/{game.key}", ""))

    def _vision(self):
        """(MinimapConfig, CompassConfig) for the selected game with the Capture tab's minimap box and
        your calibration."""
        try:
            roi = self._parse_roi()
        except ValueError:
            roi = None
        return self._game().vision(roi, self._hud())

    def on_calibrate(self) -> None:
        from calibrate_dialog import CalibrationDialog

        game = self._game()
        on_lab = self.tabs.currentWidget() is self.lab_tab
        frame = getattr(self, "_lab_frame", None) if on_lab else getattr(self, "_last_raw_frame", None)
        source = None if on_lab or self.agent is not None else (lambda: getattr(self, "_last_raw_frame", None))
        if frame is None:
            QMessageBox.information(self, "Calibrate", "No picture yet. Open the game (or the Remote Play / "
                                    "capture window) so the preview shows it, or open a recording in the Lab, "
                                    "then press Calibrate again.")
            return
        try:
            roi = self._parse_roi()
        except ValueError:
            roi = game.minimap_roi
        dlg = CalibrationDialog(game, frame, roi, self._hud(game), frame_source=source, parent=self)
        ui.style_title_bar(dlg)
        if dlg.exec() != CalibrationDialog.DialogCode.Accepted:
            return
        self.roi.setText(", ".join(f"{v:g}" for v in dlg.roi))
        self.settings.setValue(f"roi/{game.key}", self.roi.text())
        self.settings.setValue(f"hud/{game.key}", "" if dlg.hud.empty else dlg.hud.to_json())
        self._update_game_hint()
        self._log(f"Calibration saved for {game.name}: minimap box {self.roi.text()}; colours: "
                  f"{', '.join(n for n in dlg.hud.hsv_ranges(game.route_colors, game.extra_colors) if '~' not in n) or 'none'}")
        if on_lab:
            self._lab_show(self._lab_index())

    def _update_game_hint(self) -> None:
        self._show_no_ai()
        game = self._game()
        notes = []
        if not self._hud(game).empty:
            notes.append("HUD calibrated by you")
        elif not game.calibrated:
            notes.append("HUD values are estimates: press Calibrate… with the game on screen")
        if not game.has_autodrive:
            notes.append("no autodrive")
        if game.custom:
            notes.append("your game")
        self.game_hint.setText(" · ".join(notes))
        self.game_hint.setVisible(bool(notes))
        self.game_buttons["edit"].setEnabled(game.custom)
        self.game_buttons["delete"].setEnabled(game.custom)

    # ------------------------------------------------------------ your games
    def _add_game_items(self) -> None:
        for g in all_games().values():
            self.game.addItem(f"{g.name}  ·  yours" if g.custom else g.name, g.key)

    def _fill_games(self, select: str) -> None:
        """Rebuild the Game list (after adding, importing, editing or deleting) and select a game."""
        self.settings.setValue(f"roi/{self._roi_game}", self.roi.text())  # keep the current box
        self.game.blockSignals(True)
        self.game.clear()
        self._add_game_items()
        self.game.setCurrentIndex(max(0, self.game.findData(select)))
        self.game.blockSignals(False)
        self._roi_game = None  # already saved above
        self._on_game_changed()

    def _reload_games(self) -> None:
        games, problems = custom_games.load_games()
        set_custom_games(games)
        for problem in problems:
            self._log(f"Skipped a saved game: {problem}")

    def on_add_game(self) -> None:
        self._edit_game(None)

    def on_edit_game(self) -> None:
        if self._game().custom:
            self._edit_game(self._game())

    def _edit_game(self, game) -> None:
        from game_editor import GameEditor

        dlg = GameEditor(game, all_games().keys(), parent=self)
        ui.style_title_bar(dlg)
        if dlg.exec() != GameEditor.DialogCode.Accepted or dlg.result_game is None:
            return
        new = dlg.result_game
        try:
            custom_games.save_game(new)
        except (OSError, custom_games.ProfileError) as exc:
            QMessageBox.warning(self, "Game", f"Could not save the game: {exc}")
            return
        self._reload_games()
        self._fill_games(new.key)
        if game is None:
            self._log(f"Added {new.name}. Open the game, then press Calibrate… to set up its minimap.")
            self.windows.setText(", ".join(window_titles_for(self._profile().key, new.key)))
        else:
            self._log(f"Saved changes to {new.name}.")

    def on_export_game(self) -> None:
        game = self._game()
        try:
            roi = self._parse_roi()
        except ValueError:
            roi = game.minimap_roi
        default = str(Path.home() / f"{game.key}{custom_games.SUFFIX}")
        path, _ = QFileDialog.getSaveFileName(self, f"Export {game.name}", default,
                                              "Leonida game (*.leonida-game.json)")
        if not path:
            return
        if not path.endswith(custom_games.SUFFIX):
            path = path.removesuffix(".json") + custom_games.SUFFIX
        try:
            custom_games.write_file(Path(path), game, roi, self._hud(game))
        except OSError as exc:
            QMessageBox.warning(self, "Export", f"Could not write the file: {exc}")
            return
        self._log(f"Exported {game.name} with your calibration -> {path}")

    def on_import_game(self) -> None:
        import html

        path, _ = QFileDialog.getOpenFileName(self, "Import a game", str(Path.home()),
                                              "Leonida game (*.leonida-game.json *.json)")
        if not path:
            return
        try:
            game = custom_games.import_key(custom_games.read_file(Path(path)))
        except custom_games.ProfileError as exc:
            QMessageBox.warning(self, "Import", f"{Path(path).name}: {exc}")
            return
        runs = " and ".join(PLATFORM_PROFILES[p].name for p in game.platforms)
        notes = html.escape(game.prompt_context) or "<i>none</i>"
        box = QMessageBox(QMessageBox.Icon.Question, "Import a game",
                          f"<b>{html.escape(game.name)}</b><br>Runs on: {html.escape(runs)}<br>"
                          f"Window title: {html.escape(', '.join(game.window_titles)) or '-'}<br><br>"
                          f"<b>Notes for the AI</b> (they become part of its instructions, so check them):<br>"
                          f"{notes}", parent=self)
        box.setTextFormat(Qt.TextFormat.RichText)
        replace_btn = keep_btn = None
        if game.key in custom_games.GAME_PROFILES or game.key in all_games():
            replace_btn = box.addButton(f"Replace my {all_games()[game.key].name}",
                                        QMessageBox.ButtonRole.AcceptRole)
            keep_btn = box.addButton("Keep both", QMessageBox.ButtonRole.AcceptRole)
        else:
            replace_btn = box.addButton("Import", QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.exec()
        clicked = box.clickedButton()
        if clicked not in (replace_btn, keep_btn):
            return
        if clicked is keep_btn:
            from dataclasses import replace as dc_replace
            game = dc_replace(game, key=custom_games.unique_key(game.key, all_games()))
        try:
            custom_games.save_game(game)
        except (OSError, custom_games.ProfileError) as exc:
            QMessageBox.warning(self, "Import", f"Could not save the game: {exc}")
            return
        for k in (f"roi/{game.key}", f"hud/{game.key}"):  # the file brings its own calibration
            self.settings.remove(k)
        self._reload_games()
        self._fill_games(game.key)
        self._log(f"Imported {game.name} from {Path(path).name}.")

    def on_delete_game(self) -> None:
        game = self._game()
        if not game.custom:
            return
        if QMessageBox.question(self, "Delete game", f"Delete {game.name} and its calibration from Leonida? "
                                "Export it first if you want to keep a copy.") != QMessageBox.StandardButton.Yes:
            return
        try:
            custom_games.delete_game(game.key)
        except OSError as exc:
            QMessageBox.warning(self, "Delete game", f"Could not delete the file: {exc}")
            return
        self._reload_games()
        self._fill_games(DEFAULT_GAME)
        for k in (f"roi/{game.key}", f"hud/{game.key}"):
            self.settings.remove(k)
        self._log(f"Deleted {game.name}.")

    def _on_platform_changed(self) -> None:
        prof = self._profile()
        self.windows.setText(", ".join(window_titles_for(prof.key, self._game().key)))
        kind = prof.pad_type
        if sys.platform == "win32" and self._pad_type() in ("ds4", "xbox"):
            kind = "xbox" if prof.captures_game_window else "ds4"  # stays with ViGEmBus, as this player chose
        self.pad_kind.setCurrentIndex(max(0, self.pad_kind.findData(kind)))
        self.settings.setValue(f"stream_delay/{self._delay_for}", self.stream_delay.value())
        self._delay_for = prof.key
        self.stream_delay.setValue(self._saved_delay(prof))
        if prof.captures_game_window:
            self.source.setCurrentIndex(0)  # PC: capture the game window itself
        self._log(f"Platform: {prof.name}. {prof.note}")
        self._on_source_changed()

    def _on_game_changed(self) -> None:
        game = self._game()
        prev = getattr(self, "_roi_game", None)
        if prev is not None and prev != game.key:  # keep what you tuned for the previous game
            self.settings.setValue(f"roi/{prev}", self.roi.text())
        self._roi_game = game.key
        self.roi.setText(self._saved_roi(game))
        if self._profile().key not in game.platforms:  # e.g. a PC-only game: capture its own window
            self.platform.setCurrentIndex(max(0, self.platform.findData(game.platforms[0])))
        self.windows.setText(", ".join(window_titles_for(self._profile().key, game.key)))
        self.open_map_btn.setCurrentText(game.open_map)
        self.combo.setText(game.autodrive_combo)
        self.autodrive_long.setEnabled(game.has_autodrive)
        self._update_game_hint()
        self._log(f"Game: {game.name}." + ("" if game.calibrated else " (HUD settings are estimates: press "
                                                                       "Calibrate… in the Capture tab)"))
        self._on_source_changed()
