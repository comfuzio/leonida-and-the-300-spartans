"""The controller in the window: plugging it in, the manual test, the co-pilot. app.py puts the parts together."""

from __future__ import annotations

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QMessageBox

import capture
from autodrive import ROLL_GAS, combo_text, press_plan
from controller import Controller, PAD_LABELS
from copilot import Copilot, PlayerWatch
from profiles import parse_combo


class PadPart:
    # ----------------------------------------------------------- controller
    def _release(self) -> None:
        if self.controller is not None:
            self.controller.release_all()

    def _unplug_pad(self) -> None:
        """Unplug the virtual controller so the user's own controller is the only one again. A second pad
        left plugged in makes the console ask "who is playing" (Add player / L1+R1 to join in) and the
        two fight over the game."""
        pad, self.controller = self.controller, None
        if pad is None:
            return
        live = not pad.dry_run
        pad.close()
        if live:
            self._log(f"Unplugged the virtual {PAD_LABELS.get(pad.pad_type, pad.pad_type)} pad - your own "
                      "controller can take over (press its PS button if the console asks who is playing).")

    def _ensure_controller(self) -> Controller:
        want_dry = self.dry_run.isChecked()
        pad_type = self._pad_type()
        if (self.controller is None or self.controller.dry_run != want_dry or self.controller.lost
                or self.controller.pad_type != pad_type):
            if self.controller is not None:
                self.controller.close()
            for reads in (self.copilot, self.player_watch):
                if reads is not None and not want_dry:
                    reads.expect_virtual_pad()  # never read Leonida's own pad back as "the player"
            self.controller = Controller(dry_run=want_dry, pad_type=pad_type)
            if self.controller.dry_run:
                why = "" if want_dry else f" ({self.controller.error})"
                self._log(f"Controller: DRY RUN - no inputs will be sent{why}.")
                if self.controller.hint:
                    self._log("FIX: " + self.controller.hint)
            else:
                self._log(f"Controller: LIVE virtual {PAD_LABELS.get(pad_type, pad_type)} pad connected.")
        return self.controller

    def _pad_type(self) -> str:
        return self.pad_kind.currentData() or self._profile().pad_type

    def _pad_ready_or_dry_ok(self) -> bool:
        """Dry run is off: plug the pad in now. If the driver is missing, say so and let the user choose
        between a dry run and cancelling, instead of silently running with no input reaching the game."""
        pad = self._ensure_controller()
        if not pad.dry_run:
            return True
        box = QMessageBox(QMessageBox.Icon.Warning, "No virtual controller",
                          "Dry run is off, but no controller input can be sent.", parent=self)
        box.setInformativeText((pad.hint or pad.error or "The virtual controller is unavailable.")
                               + "\n\nStart anyway as a dry run (the AI watches and plans, nothing is pressed)?")
        dry = box.addButton("Start as dry run", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.exec()
        if box.clickedButton() is not dry:
            return False
        self.dry_run.setChecked(True)
        return True

    # ------------------------------------------------- manual input test
    def _test_allowed(self, what: str) -> bool:
        if self.agent is not None and self.agent.running:
            QMessageBox.information(self, "Test input", "Stop the agent first.")
            return False
        if self.dry_run.isChecked():
            QMessageBox.information(self, "Test input", "Dry run is on, so nothing would be sent.\n\n"
                                    "Untick Dry run to send a real test input.")
            return False
        target = ("the console via your Remote Play app (keep it open and connected)"
                  if not self._profile().captures_game_window else "the game")
        ok = QMessageBox.question(self, "Send a real input?",
                                  f"This plugs in the virtual controller and sends {what} to {target}.\n\n"
                                  "Make sure nobody else is playing right now.")
        return ok == QMessageBox.StandardButton.Yes

    def _focus_input_window(self) -> int:
        """Bring the window that reads the controller to the front (the Remote Play client, or the PC
        game itself) and return how many ms to wait before sending input."""
        pc = self._profile().captures_game_window
        title = capture.focus_window(self._titles() if pc else capture.INPUT_CLIENT_TITLES, game=pc)
        if title:
            self._log(f"Brought '{title}' to the front so it receives the controller.")
            return 600
        self._log("Could not bring the Remote Play / game window to the front - click it yourself; many "
                  "apps ignore a controller while their window is in the background.")
        return 0

    def _later(self, ms: int, step) -> None:
        """One step of a controller test, unless F12 or Start comes first."""
        number = self._test_n
        QTimer.singleShot(ms, lambda: step() if number == self._test_n else None)

    def _end_test(self) -> None:
        self._test_n += 1
        self._release()
        self.test_combo_btn.setEnabled(True)

    def _test_press(self) -> None:
        name = self.test_btn_pick.currentText()
        if not self._test_allowed(f"one {name} press"):
            return
        pad = self._ensure_controller()
        if pad.dry_run:
            self._log(f"Test input: controller unavailable. {pad.hint or pad.error}")
            return
        delay = self._focus_input_window()

        def press() -> None:
            pad.hold(name)
            QTimer.singleShot(150, pad.release_all)
            QTimer.singleShot(1500, self._unplug_after_test)
            self._log(f"Test input: pressed {name} once ({PAD_LABELS.get(pad.pad_type, pad.pad_type)}).")

        self._later(delay, press)

    def _test_combo(self) -> None:
        try:
            steps = parse_combo(self.combo.text())
        except ValueError as exc:
            QMessageBox.warning(self, "Autodrive sequence", str(exc))
            return
        text = combo_text(steps)
        rolls = self._game().autodrive_bars
        if not self._test_allowed(f"the autodrive sequence ({text})" + (
                ". The vehicle rolls forward for a few seconds: get in one first, with a destination set and the "
                "road ahead clear" if rolls else "")):
            return
        pad = self._ensure_controller()
        if pad.dry_run:
            self._log(f"Test input: controller unavailable. {pad.hint or pad.error}")
            return
        self.test_combo_btn.setEnabled(False)
        delay = self._focus_input_window()
        self._log(f"Test input: sending {text}")
        if rolls:  # a firm press starts the engine, gentle gas keeps it rolling
            self._later(delay, lambda: pad.set_axes(rt=0.7))
            self._later(delay + 500, lambda: pad.set_axes(rt=ROLL_GAS))
            delay += 2500
        for op, name, pause in press_plan(steps, 0.6):  # all on the GUI timer
            self._later(delay, lambda f=pad.hold if op == "hold" else pad.release, n=name: f(n))
            delay += int(pause * 1000)
        self._later(delay, pad.release_all)
        self._later(delay, lambda: (self.test_combo_btn.setEnabled(True),
                                          self._log("Test input: sequence done."),
                                          self._unplug_after_test()))

    def _unplug_after_test(self) -> None:
        if self.unplug_after_run.isChecked() and (self.agent is None or not self.agent.running):
            self._unplug_pad()  # never pull the pad out from under a run

    # ------------------------------------------------------------ co-pilot
    def _watch_player(self, on: bool) -> None:
        """For goals without AI when the co-pilot is off: notice that the player presses something."""
        if not on:
            watch, self.player_watch = self.player_watch, None
            if watch is not None:
                watch.stop()
            return
        if self.copilot is not None or self.player_watch is not None:
            return
        if self.controller is not None and not self.controller.dry_run:
            self._unplug_pad()  # plugged in again in a moment, so that it can be told from the player's
        self.player_watch = PlayerWatch(self.bridge.log.emit)
        self.player_watch.start()
        if not self.player_watch.ready.wait(3.0):
            self._log("WARNING: Your own controller cannot be watched. Press Stop or F12 to stop Leonida.")
            self._watch_player(False)

    def _start_copilot(self) -> None:
        if self.copilot is not None:
            return
        if self.controller is not None and not self.controller.dry_run:
            self._unplug_pad()  # replugged at the next Start/Test, so co-pilot can tell it from yours
        self.copilot = Copilot(pad_getter=lambda: self.controller, log_fn=self.bridge.log.emit,
                               prefer_name=self.copilot_pick.currentText(), idle_s=self.copilot_idle.value())
        self.copilot.start()
        QTimer.singleShot(1500, self._fill_copilot_pads)

    def _stop_copilot(self) -> None:
        if self.copilot is not None:
            self.copilot.stop()
            self.copilot = None
            self._release()

    def on_copilot_toggled(self, on: bool) -> None:
        if self.agent is not None and self.agent.running:
            self._log("Co-pilot changes take effect at the next Start.")
        if on:
            self._start_copilot()
        else:
            self._stop_copilot()
            self._log("Co-pilot off: your controller is no longer passed through.")

    def _fill_copilot_pads(self) -> None:
        if self.copilot is None:
            return
        current = self.copilot_pick.currentText()
        names = [p.name for p in self.copilot.pads]
        self.copilot_pick.clear()
        self.copilot_pick.addItems(names or ([current] if current else []))
        if current in names:
            self.copilot_pick.setCurrentText(current)
        if not names:
            self._log("Co-pilot: no controller found. Connect yours to the PC (and allow Leonida in HidHide), "
                      "then press Refresh." if not self.copilot.error else self.copilot.error)

    def on_unplug_clicked(self) -> None:
        if self.agent is not None and self.agent.running:
            QMessageBox.information(self, "Unplug controller", "Stop the agent first.")
            return
        if self.controller is None or self.controller.dry_run:
            self._log("No virtual controller is connected.")
            self._unplug_pad()
            return
        self._unplug_pad()
