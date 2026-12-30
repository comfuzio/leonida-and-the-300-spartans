"""The window's footage lab. app.py puts the parts together."""

from __future__ import annotations

import logging
import threading
from pathlib import Path
from typing import get_args

import cv2
import numpy as np

from PySide6.QtCore import QUrl, Slot
from PySide6.QtGui import QDesktopServices, QImage
from PySide6.QtWidgets import QMessageBox

import lab as labmod
from ai_providers import PROVIDERS
from claude_brain import Action
from footage import Label, Recording, list_recordings, split_list
from hazards import HAZARD_KINDS
from vision_gps import CompassTracker, GpsTracker, draw_overlay

log = logging.getLogger("leonida")


class LabPart:
    # ------------------------------------------------------------- footage lab
    def _refresh_recordings(self) -> None:
        current = self.lab_rec.currentData()
        self.lab_rec.blockSignals(True)
        self.lab_rec.clear()
        for path in list_recordings():
            try:
                rec = Recording.load(path)
            except (OSError, ValueError, TypeError, KeyError) as exc:
                log.warning("The recording %s cannot be read and is left out: %r", path, exc)
                continue
            self.lab_rec.addItem(rec.summary(), str(path))
        idx = self.lab_rec.findData(current) if current else -1
        self.lab_rec.setCurrentIndex(idx if idx >= 0 else 0)
        self.lab_rec.blockSignals(False)
        self._on_lab_rec_changed()

    def _on_lab_rec_changed(self) -> None:
        path = self.lab_rec.currentData()
        self.lab_recording = Recording.load(Path(path)) if path else None
        rec = self.lab_recording
        has = rec is not None and bool(rec.samples)
        for w in (self.lab_slider, self.lab_next_btn, self.lab_save_btn, self.lab_copy_btn, self.lab_replay_btn,
                  self.lab_report_btn, self.lab_folder_btn):
            w.setEnabled(has)
        if not has:
            self.lab_info.setText("No recording yet: tick 'Record footage' below and run a session (Dry run is "
                                  "fine). Every frame the AI looks at is saved here.")
            return
        self.lab_slider.blockSignals(True)
        self.lab_slider.setMaximum(len(rec.samples) - 1)
        self.lab_slider.setValue(0)
        self.lab_slider.blockSignals(False)
        self._lab_show(0)

    def _lab_index(self) -> int:
        return self.lab_slider.value()

    def _lab_show(self, i: int) -> None:
        rec = self.lab_recording
        if rec is None or not rec.samples:
            return
        s = rec.samples[max(0, min(i, len(rec.samples) - 1))]
        frame = cv2.imdecode(np.frombuffer(rec.frame_bytes(s), np.uint8), cv2.IMREAD_COLOR)
        self._lab_frame = frame
        if frame is not None and self.tabs.currentWidget() is self.lab_tab:
            # The overlay uses the selected game and the Capture tab's minimap box, so both can be tuned on
            # recorded frames.
            minimap_cfg, compass_cfg = self._vision()
            compass = CompassTracker(compass_cfg).analyze(frame) if compass_cfg.enabled else None
            out = draw_overlay(frame, GpsTracker(minimap_cfg).analyze(frame), compass)
            rgb = cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
            h, w = rgb.shape[:2]
            self.video.set_image(QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy())
        d = s.decision or {}
        seen = ", ".join((d.get("pickups_seen") or []) + [f"🏆 {t}" for t in d.get("trophies_seen") or []]
                          + [f"⚠ {h}" for h in d.get("hazards_seen") or []])
        lab = rec.labels.get(s.id)
        self.lab_info.setText(
            f"#{s.id} of {len(rec.samples)} · {s.target or s.objective[:60]} · "
            f"{'labelled' if lab else 'not labelled'} ({len(rec.labels)} labelled)\n"
            + (f"AI said: {d.get('action')} · {d.get('target_status')}" + (f" · saw {seen}" if seen else "")
               + f"\n{d.get('observation', '')}" if d else f"AI error: {s.error}"))
        lab = lab or Label()
        self.lab_actions.setText(", ".join(lab.actions or []))
        self.lab_status.setCurrentIndex(max(0, self.lab_status.findData(lab.target_status or "")))
        self.lab_pickups.setText(self._lab_list_text(lab.pickups))
        self.lab_trophies.setText(self._lab_list_text(lab.trophies))
        self.lab_hazards.setText(self._lab_list_text(lab.hazards))
        self.lab_note.setText(lab.note)

    @staticmethod
    def _lab_list_text(items: list[str] | None) -> str:
        return "" if items is None else ("none" if not items else ", ".join(items))

    @staticmethod
    def _lab_list(text: str) -> list[str] | None:
        t = text.strip()
        if not t:
            return None
        return [] if t.lower() in ("none", "-", "0") else split_list(t)

    def on_lab_copy(self) -> None:
        rec = self.lab_recording
        if rec is None:
            return
        d = rec.samples[self._lab_index()].decision or {}
        self.lab_actions.setText(d.get("action", ""))
        self.lab_status.setCurrentIndex(max(0, self.lab_status.findData(d.get("target_status", ""))))
        self.lab_pickups.setText(self._lab_list_text(d.get("pickups_seen") or []))
        self.lab_trophies.setText(self._lab_list_text(d.get("trophies_seen") or []))
        self.lab_hazards.setText(self._lab_list_text(d.get("hazards_seen") or []) if "hazards_seen" in d else "")

    def on_lab_save(self) -> None:
        rec = self.lab_recording
        if rec is None:
            return
        s = rec.samples[self._lab_index()]
        actions = split_list(self.lab_actions.text())
        allowed = set(get_args(Action))
        bad = [a for a in actions if a not in allowed]
        if bad:
            QMessageBox.warning(self, "Label", f"Unknown action(s): {', '.join(bad)}\n\nUse: {', '.join(sorted(allowed))}")
            return
        hazards = self._lab_list(self.lab_hazards.text())
        bad_hazards = [h for h in (hazards or []) if h not in HAZARD_KINDS]
        if bad_hazards:
            QMessageBox.warning(self, "Label", f"Unknown hazard category(s): {', '.join(bad_hazards)}\n\n"
                                f"Use: {', '.join(HAZARD_KINDS)}")
            return
        rec.set_label(s.id, Label(actions=actions or None, target_status=self.lab_status.currentData() or None,
                                  pickups=self._lab_list(self.lab_pickups.text()),
                                  trophies=self._lab_list(self.lab_trophies.text()),
                                  hazards=hazards,
                                  note=self.lab_note.text().strip()))
        if self._lab_index() < self.lab_slider.maximum():
            self.lab_slider.setValue(self._lab_index() + 1)
        else:
            self._lab_show(self._lab_index())

    def on_lab_next_unlabelled(self) -> None:
        rec = self.lab_recording
        if rec is None:
            return
        n = len(rec.samples)
        for k in range(1, n + 1):
            i = (self._lab_index() + k) % n
            if rec.samples[i].id not in rec.labels:
                self.lab_slider.setValue(i)
                return
        self._log("Lab: every frame of this recording is labelled.")

    def on_lab_replay(self) -> None:
        rec = self.lab_recording
        if rec is None or not rec.samples:
            return
        if self.agent is not None:
            QMessageBox.information(self, "Replay", "Stop the agent before replaying footage.")
            return
        ids = [s.id for s in rec.samples if not self.lab_labelled_only.isChecked() or s.id in rec.labels]
        if not ids:
            QMessageBox.information(self, "Replay", "No labelled frames yet - label some or untick "
                                    "'Only labelled frames'.")
            return
        prov, model = self._prov(), self._model_id()
        info = PROVIDERS[prov]
        est = labmod.estimate_replay(rec, prov, model, ids)
        cost = f"about {info.currency}{est:.3f} (rough estimate)" if est is not None else "unknown (not in the price list)"
        if QMessageBox.question(self, "Replay footage",
                                f"Ask {info.name} / {model} about {len(ids)} recorded frame(s)?\n\n"
                                f"Cost: {cost}, billed to your {info.name} account.") \
                != QMessageBox.StandardButton.Yes:
            return
        brain = self._make_brain(rules=rec.meta.get("rules"))
        if brain is None:
            return
        self._lab_stop = threading.Event()
        self.lab_replay_btn.setEnabled(False)
        self.lab_stop_btn.setEnabled(True)
        self._log(f"Lab: replaying {len(ids)} frames with {info.name} / {model}…")

        def work() -> None:
            try:
                run = labmod.replay(rec, brain, prov, ids, workers=3, stop=self._lab_stop,
                                    progress=lambda i, n, s: self.bridge.lab_progress.emit(f"  [{i}/{n}] {s}"))
                self.bridge.lab_done.emit(run, "")
            except Exception as exc:  # noqa: BLE001
                self.bridge.lab_done.emit(None, repr(exc))

        threading.Thread(target=work, name="LabReplay", daemon=True).start()

    @Slot(object, str)
    def on_lab_done(self, run, err: str) -> None:
        self.lab_replay_btn.setEnabled(True)
        self.lab_stop_btn.setEnabled(False)
        rec = self.lab_recording
        if run is None or rec is None:
            self._log(f"Lab: replay failed - {err}")
            return
        sc = labmod.score(rec, run, labmod.recorded_run(rec))
        self._log("Lab result: " + " · ".join(f"{k} {v}" for k, v in sc.row().items()))
        path = labmod.write_report(rec)
        self._log(f"Lab: comparison report -> {path}")

    def on_lab_report(self) -> None:
        if self.lab_recording is not None:
            QDesktopServices.openUrl(QUrl.fromLocalFile(str(labmod.write_report(self.lab_recording))))
