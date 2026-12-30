"""The window's About dialog and updates. app.py puts the parts together."""

from __future__ import annotations

import threading
import time
from pathlib import Path

from PySide6.QtCore import Slot
from PySide6.QtWidgets import QMessageBox

import ui
import updater
from about import AboutDialog
from version import __version__


class UpdatesPart:
    # ------------------------------------------------------------ about / updates
    def on_about(self) -> None:
        dlg = self._about = AboutDialog(self, self.settings.value("update_auto_check", True, type=bool),
                                        updater.install_kind(), self._beta_channel())
        dlg.check_btn.clicked.connect(lambda: self.check_for_updates(manual=True))
        dlg.beta.toggled.connect(lambda on: self.settings.setValue("update_beta", on))
        dlg.exec()
        self.settings.setValue("update_auto_check", dlg.auto.isChecked())
        self.settings.setValue("update_beta", dlg.beta.isChecked())
        self._about = None

    def _beta_channel(self) -> bool:
        """True when the user asked to be offered test builds (GitHub pre-releases) too."""
        return self.settings.value("update_beta", False, type=bool)

    def check_for_updates(self, manual: bool) -> None:
        if self._about is not None:
            self._about.check_btn.setEnabled(False)
            self._about.set_status("Checking GitHub for a newer version…")

        beta = self._beta_channel()

        def work() -> None:
            try:
                self.bridge.update_checked.emit(updater.check_latest(include_beta=beta), "", manual)
            except Exception as exc:  # noqa: BLE001 - network problems must never bother the user
                self.bridge.update_checked.emit(None, str(exc), manual)

        threading.Thread(target=work, name="UpdateCheck", daemon=True).start()

    @Slot(object, str, bool)
    def on_update_checked(self, rel, err: str, manual: bool) -> None:
        dlg = self._about
        if dlg is not None:
            dlg.check_btn.setEnabled(True)
        if err:
            if dlg is not None:
                dlg.set_status(f"Could not check: {err}", ui.WARN)
            if manual:
                self._log(f"Update check failed: {err}")
            return
        self.settings.setValue("update_last_check", time.time())
        if rel is None or not rel.newer:
            text = (f"You have the latest version (v{__version__})." if rel is not None
                    else f"No release has been published yet (you have v{__version__}).")
            if dlg is not None:
                dlg.set_status("✓ " + text, ui.SUCCESS)
            if manual and dlg is None:
                self._log(text)
            return
        link = f'<a style="color:{ui.ACCENT}" href="{rel.url}">release notes</a>'
        what = "Test build" if rel.prerelease else "Version"
        if dlg is not None:
            dlg.set_status(f"{what} {rel.version} is available ({link}).", ui.INFO)
        if not manual and self.settings.value("update_skip", "") == rel.version:
            self._log(f"{what} {rel.version} is available (skipped). Update from About when you want it.")
            return
        self._log(f"UPDATE: {what.lower()} {rel.version} is available (you have {__version__}).")
        self._offer_update(rel, manual)

    def _offer_update(self, rel, manual: bool) -> None:
        notes = rel.notes.strip()
        if len(notes) > 1200:
            notes = notes[:1200].rsplit("\n", 1)[0] + "\n…"
        test = getattr(rel, "prerelease", False)
        box = QMessageBox(QMessageBox.Icon.Information, "Test build available" if test else "Update available",
                          f"Leonida {rel.version}{' (test build)' if test else ''} is available - you have "
                          f"{__version__}.", parent=self)
        warn = ("This is a test build for trying new features early: it may have bugs. Untick \"Include test "
                "builds\" in About to go back to normal releases.\n\n") if test else ""
        box.setInformativeText(warn + (notes or "No release notes.") + "\n\nUpdating closes Leonida, installs the "
                               "new version in a console window and starts it again. Your settings, keys, records "
                               "and footage are kept.")
        update = box.addButton("Update now", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        skip = None if manual else box.addButton("Skip this version", QMessageBox.ButtonRole.DestructiveRole)
        box.exec()
        if box.clickedButton() is update:
            self.start_update(rel)
        elif skip is not None and box.clickedButton() is skip:
            self.settings.setValue("update_skip", rel.version)
            self._log(f"Version {rel.version} skipped - you can still update from About.")

    def start_update(self, rel) -> None:
        if self.agent is not None:
            QMessageBox.information(self, "Update", "Stop the agent before updating.")
            return
        kind = updater.install_kind()
        if kind == "frozen":
            if not rel.build_url():
                QMessageBox.information(self, "Update", f"Release {rel.version} has no download for this PC yet."
                                        f"\n\nRelease page: {rel.url}")
                return
            self._log(f"Downloading Leonida {rel.version}… (Leonida restarts when it is ready)")
            if self._about is not None:
                self._about.set_status(f"Downloading {rel.version}…", ui.INFO)

            def work() -> None:
                try:
                    new_dir = updater.stage_build(rel, log=self.bridge.log.emit)
                    self.bridge.update_staged.emit(rel, str(new_dir), "")
                except Exception as exc:  # noqa: BLE001
                    self.bridge.update_staged.emit(rel, "", str(exc))

            threading.Thread(target=work, name="UpdateDownload", daemon=True).start()
            return
        if kind == "git":
            blocker = updater.git_blocker()
            if blocker:
                QMessageBox.information(self, "Update", f"Leonida can't update this git checkout by itself: "
                                        f"{blocker}.\n\nRelease page: {rel.url}")
                return
        try:
            updater.launch_update(rel)
        except OSError as exc:
            QMessageBox.critical(self, "Update", f"Could not start the updater:\n{exc}")
            return
        self._log(f"Updating to {rel.version} - Leonida will restart.")
        self._save_settings()
        self.close()

    @Slot(object, str, str)
    def on_update_staged(self, rel, new_dir: str, err: str) -> None:
        if err:
            self._log(f"Update failed: {err}")
            QMessageBox.warning(self, "Update", f"The update could not be downloaded:\n{err}\n\nRelease page: {rel.url}")
            return
        if self.agent is not None:
            self._log("Update downloaded but the agent is running - update again from About when it is stopped.")
            return
        try:
            updater.launch_frozen_update(rel, Path(new_dir))
        except OSError as exc:
            QMessageBox.critical(self, "Update", f"Could not start the updater:\n{exc}")
            return
        self._log(f"Installing {rel.version} - Leonida will restart.")
        self._save_settings()
        if self._about is not None:
            self._about.accept()
        self.close()
