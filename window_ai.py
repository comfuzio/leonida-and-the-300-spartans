"""The window's AI tab: provider, key, models. app.py puts the parts together."""

from __future__ import annotations

import importlib
import logging
import threading

lazy import anthropic  # slow to load, and only needed with an AI
from PySide6.QtCore import Qt, Slot
from PySide6.QtWidgets import QComboBox, QLineEdit, QMessageBox

import secrets_store
import ui
from ai_providers import DEFAULT_PROVIDER, PROVIDERS, list_models, make_brain, model_label, verify_key
from capture import KEY_STORE_NAME
from claude_brain import estimate_cost
from goals import EXAMPLES

log = logging.getLogger("leonida")


class AiPart:
    # --------------------------------------------------------- AI provider / key
    def _prov(self) -> str:
        return self.provider.currentData() or DEFAULT_PROVIDER

    def _model_id(self) -> str:
        """Model ID from the dropdown (items show id · tier · price; typed text is taken as the id)."""
        if not self.model.isEditable():
            return self.model.currentData() or ""
        text = self.model.currentText().strip()
        idx = self.model.findText(text)
        if idx >= 0 and self.model.itemData(idx):
            return self.model.itemData(idx)
        return text.split()[0] if text else ""

    def _fill_models(self, extra: list[str] | None = None) -> None:
        info = PROVIDERS[self._prov()]
        want = self.settings.value(f"model/{info.key}", "") or (self.settings.value("model", "")
                                                                 if info.key == "claude" else "") \
            or info.default_model
        self.model.blockSignals(True)
        self.model.clear()
        known = {m.id for m in info.models}
        for m in info.models:
            self.model.addItem(model_label(m, info.currency), m.id)
            if not m.vision:
                self.model.setItemData(self.model.count() - 1, "Text only: can plan achievements but cannot "
                                       "see the screen, so it cannot drive", Qt.ItemDataRole.ToolTipRole)
        unknown = "local · free" if info.local else "price unknown"

        def add_plain(mid: str) -> None:  # editable boxes show the item text, so keep it to the id
            if self.model.isEditable():
                self.model.addItem(mid, mid)
                self.model.setItemData(self.model.count() - 1, unknown, Qt.ItemDataRole.ToolTipRole)
            else:
                self.model.addItem(f"{mid}   ·   {unknown}", mid)

        for mid in extra or []:
            if mid not in known:
                add_plain(mid)
        idx = self.model.findData(want)
        if idx < 0 and want and not self.model.isEditable():  # e.g. a model chosen after Refresh earlier
            add_plain(want)
            idx = self.model.count() - 1
        if idx >= 0:
            self.model.setCurrentIndex(idx)
        elif self.model.isEditable():
            self.model.setEditText(want)
        self.model.blockSignals(False)

    def _on_provider_changed(self) -> None:
        info = PROVIDERS[self._prov()]
        # Fixed list (shows "id · tier · price", elided at the end) for known providers; free text for
        # custom servers, whose model names Leonida cannot know.
        self.model.setEditable(info.custom_url)
        if info.custom_url:
            self.model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
            self.model.lineEdit().setPlaceholderText("model name, or press Refresh")
        self._fill_models()
        self._load_base_url(info)
        self.base_url.setEnabled(info.custom_url)
        self._ai_form.setRowVisible(self.base_url, info.custom_url)
        for row in (self._key_row, self.get_key):  # local models need no key
            self._ai_form.setRowVisible(row, not info.local)
        for b in (self.key_test_btn, self.key_remove_btn):  # the status line stays: it shows check results
            b.setVisible(not info.local)
        self._ai_form.setRowVisible(self.effort, not info.local)
        self.vision_btn.setVisible(info.local)
        link = (f'<a style="color:{ui.ACCENT}; text-decoration:none" href="{info.keys_url}">Get a key ↗</a>  ·  '
                if info.keys_url else "")
        extra = "" if info.can_search else ("<br>Guide search needs a Claude or OpenAI key; with only this "
                                             "provider, paste guide URLs and press Fetch.")
        self.get_key.setText(f"{link}kept in {KEY_STORE_NAME}{extra}")
        self._refresh_key_status()

    def _load_base_url(self, info) -> None:
        """Server URL per provider (Ollama, LM Studio and custom servers each keep their own)."""
        if self._url_prov is not None and PROVIDERS[self._url_prov].custom_url:
            self.settings.setValue(f"base_url/{self._url_prov}", self.base_url.text().strip())
        self._url_prov = info.key
        legacy = self.settings.value("custom_base_url", "") if info.key == "custom" else ""
        self.base_url.setText(self.settings.value(f"base_url/{info.key}", "") or legacy or (info.base_url or ""))
        self.base_url.setPlaceholderText(info.base_url or "http://localhost:8000/v1  (any OpenAI-compatible server)")

    def on_vision_check(self) -> None:
        prov = self._prov()
        url, model = self.base_url.text().strip(), self._model_id()
        self.vision_btn.setEnabled(False)
        self.key_status.setText("Checking: listing models, then sending a random test image…")
        self._log(f"{PROVIDERS[prov].name}: vision check" + (f" of {model}" if model else "") + "…")

        def work() -> None:
            from local_ai import verify_local_vision
            self.bridge.vision_checked.emit(*verify_local_vision(url, model, prov))

        threading.Thread(target=work, name="VisionCheck", daemon=True).start()

    @Slot(bool, str, object, str)
    def on_vision_checked(self, ok: bool, msg: str, models, selected: str) -> None:
        self.vision_btn.setEnabled(True)
        if models:
            self.settings.setValue(f"model/{self._prov()}", selected)
            self._fill_models(list(models))
        self.key_status.setText(("✓ " if ok else "✗ ") + msg)
        self.key_status.setStyleSheet(f"color: {ui.SUCCESS if ok else ui.DANGER};")
        self._log(f"Vision check: {msg}" if ok else f"WARNING: vision check failed - {msg}")

    def warm_up(self) -> None:
        """Load the library of the chosen AI in the background, so the first question does not wait for it.

        It takes seconds, so the start of the program does not wait either, and without a key it is not loaded at all."""
        prov = self._prov()
        if not (PROVIDERS[prov].local or secrets_store.load_key(prov) or secrets_store.env_key_present(prov)):
            return
        library = {"claude": "anthropic", "gemini": "google.genai"}.get(prov, "openai")

        def work() -> None:
            try:
                importlib.import_module(library)
            except Exception as exc:  # noqa: BLE001 - the first question tries again and tells the player
                log.warning("Could not load %s: %s", library, exc)

        threading.Thread(target=work, name="LoadAI", daemon=True).start()

    def _refresh_key_status(self) -> None:
        prov = self._prov()
        info = PROVIDERS[prov]
        stored = secrets_store.load_key(prov)
        hint = f"Paste your {info.name.split(' (')[0]} key" + (f" ({info.key_prefix}…)" if info.key_prefix else "")
        if info.local:
            self.key_status.setText("Runs on this computer: no key, no fees. Start the server, load a vision "
                                    "model, then press Vision check.")
            self.key_status.setStyleSheet(f"color: {ui.MUTED};")
        elif stored:
            self.key_edit.setPlaceholderText(f"Saved {secrets_store.mask(stored)} · paste to replace")
            self.key_status.setText("✓ Key saved")
            self.key_status.setStyleSheet(f"color: {ui.SUCCESS};")
        elif secrets_store.env_key_present(prov):
            self.key_edit.setPlaceholderText(hint)
            self.key_status.setText(f"Using {' / '.join(info.env_vars)} from the environment")
            self.key_status.setStyleSheet(f"color: {ui.INFO};")
        else:
            self.key_edit.setPlaceholderText(hint)
            self.key_status.setText("No key needed for a local server" if prov == "custom"
                                    else "No key yet - paste one above")
            self.key_status.setStyleSheet(f"color: {ui.MUTED if prov == 'custom' else ui.WARN};")
        self.key_remove_btn.setEnabled(bool(stored))

    def on_key_save(self) -> None:
        prov = self._prov()
        key = self.key_edit.text().strip()
        if not key:
            return
        if not secrets_store.looks_like_key(key, prov):
            info = PROVIDERS[prov]
            self.key_status.setText(f"That doesn't look like a {info.name} key"
                                    + (f" (starts with {info.key_prefix})" if info.key_prefix else ""))
            self.key_status.setStyleSheet(f"color: {ui.DANGER};")
            return
        try:
            secrets_store.save_key(key, prov)
        except Exception as exc:
            QMessageBox.critical(self, "API key", f"Could not save to {KEY_STORE_NAME}:\n{exc}")
            return
        self.key_edit.clear()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self._refresh_key_status()
        self._log(f"{PROVIDERS[prov].name} key saved ({secrets_store.mask(key)}). Testing it…")
        self.on_key_test()

    def on_key_test(self) -> None:
        prov = self._prov()
        typed = self.key_edit.text().strip()
        key = typed if secrets_store.looks_like_key(typed, prov) else secrets_store.resolve_key(prov)
        url = self.base_url.text().strip() or None
        self.key_test_btn.setEnabled(False)
        self.key_status.setText("Testing…")
        self.key_status.setStyleSheet(f"color: {ui.MUTED};")
        threading.Thread(target=lambda: self.bridge.key_test.emit(*verify_key(prov, key, url)),
                         name="KeyTest", daemon=True).start()

    @Slot(bool, str)
    def on_key_tested(self, ok: bool, msg: str) -> None:
        self.key_test_btn.setEnabled(True)
        self.key_status.setText(("✓ " if ok else "✗ ") + msg)
        self.key_status.setStyleSheet(f"color: {ui.SUCCESS if ok else ui.DANGER};")
        name = PROVIDERS[self._prov()].name
        self._log(f"{name} key test: {msg}" if ok else f"WARNING: {name} key test failed - {msg}")

    def on_key_remove(self) -> None:
        name = PROVIDERS[self._prov()].name
        if QMessageBox.question(self, "Remove API key", f"Remove the saved {name} key from this computer?") \
                != QMessageBox.StandardButton.Yes:
            return
        try:
            secrets_store.delete_key(self._prov())
        except Exception as exc:  # noqa: BLE001 - each vault raises its own errors
            log.warning("The %s key could not be removed from %s: %r. Remove it there by hand.", name, KEY_STORE_NAME, exc)
            self._refresh_key_status()
            return
        self._refresh_key_status()
        self._log(f"{name} key removed from {KEY_STORE_NAME}.")

    def on_refresh_models(self) -> None:
        prov = self._prov()
        key = secrets_store.resolve_key(prov)
        url = self.base_url.text().strip() or None
        self.models_btn.setEnabled(False)

        def work() -> None:
            try:
                self.bridge.models_done.emit(list_models(prov, key, url), "")
            except Exception as exc:  # noqa: BLE001 - each SDK raises its own errors
                self.bridge.models_done.emit([], str(exc).splitlines()[0][:200] if str(exc) else repr(exc))

        threading.Thread(target=work, name="ListModels", daemon=True).start()

    @Slot(list, str)
    def on_models_done(self, ids: list, err: str) -> None:
        self.models_btn.setEnabled(True)
        if err:
            self._log(f"Could not list models: {err}")
            return
        self._fill_models(ids)
        self._log(f"{PROVIDERS[self._prov()].name}: {len(ids)} models available to your key.")

    # ------------------------------------------- guides search, plans, queue
    def _claude_client(self) -> anthropic.Anthropic | None:
        """Claude client when a Claude key is available (guide search, web_fetch fallback), else None."""
        key = secrets_store.load_key("claude")
        if key is None and not secrets_store.env_key_present("claude"):
            return None
        try:
            return anthropic.Anthropic(api_key=key, max_retries=1, timeout=120.0) if key \
                else anthropic.Anthropic(max_retries=1, timeout=120.0)
        except Exception:  # noqa: BLE001
            return None

    def _make_brain(self, rules: str | None = None):
        """Brain for the selected provider/model. Shows a message and returns None on failure."""
        prov = self._prov()
        info = PROVIDERS[prov]
        key = secrets_store.resolve_key(prov)
        # Claude may also use an `ant auth login` profile; a local OpenAI-compatible server may need no key.
        if key is None and prov not in ("claude", "custom") and not info.local:
            QMessageBox.information(self, "API key", f"No {info.name} key is saved yet.\n\nPaste one in the AI tab.\n\n{EXAMPLES}")
            self.tabs.setCurrentWidget(self.claude_tab)
            self.key_edit.setFocus()
            return None
        try:
            return make_brain(prov, self._model_id(), self.effort.currentText(), key, rules,
                              self.base_url.text().strip() or None)
        except Exception as exc:  # noqa: BLE001
            QMessageBox.critical(self, "AI client", f"Could not create the {info.name} client:\n{exc}")
            return None

    def _track_cost(self, model: str, usage) -> float:
        cost = estimate_cost(model, usage)  # Claude web_fetch, billed in USD
        if self.recorder is not None and self.recorder.currency == "$":
            self.recorder.cost_usd += cost
        return cost
