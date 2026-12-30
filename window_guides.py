"""The window's guides, plans and queue. app.py puts the parts together."""

from __future__ import annotations

import logging
import threading

from PySide6.QtCore import QUrl, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import QApplication, QMessageBox

import secrets_store
from achievement_planner import PlanResult, plan_achievement, plan_from_guide, plan_without_ai
from ai_providers import PROVIDERS
from claude_brain import DEFAULT_MODEL, estimate_cost
from guide_finder import GuideHit, fetch_many, find_guides, find_guides_openai, find_leonida_guide
from ign_scraper import Guide, GuideError, combine_guides, covers, fetch_guide, guide_from_clipboard, numbered_item
from learned import FAILED
from leonida_guides import same_game
from missions import MissionQueue, Target
from places import place_notes
from reports import REPORTS_DIR, progress_report

log = logging.getLogger("leonida")


class GuidesPart:
    def on_fetch(self) -> None:
        url = self.url.text().strip()
        if not url:
            self._log("Enter a guide URL first.")
            return
        self.fetch_btn.setEnabled(False)
        self.guide_status.setText("Fetching...")
        client = self._claude_client()

        def work() -> None:
            try:
                self.bridge.guide_done.emit(fetch_guide(url, client=client, pricing=estimate_cost), "")
            except GuideError as exc:
                self.bridge.guide_done.emit(None, str(exc))
            except Exception as exc:
                self.bridge.guide_done.emit(None, repr(exc))

        threading.Thread(target=work, name="GuideFetch", daemon=True).start()

    def on_paste_guide(self) -> None:
        """Guide text copied from the user's own browser - for sites that block scripts and AI fetchers."""
        data = QApplication.clipboard().mimeData()
        html = data.html() if data is not None and data.hasHtml() else ""
        text = data.text() if data is not None and data.hasText() else ""
        try:
            guide = guide_from_clipboard(html, text, self.url.text().strip())
        except GuideError as exc:
            self.guide_status.setText(str(exc))
            self._log(f"Paste guide: {exc}")
            return
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(guide.sections)} sections · {guide.char_count:,} chars "
                                  "(pasted)")
        self._log(f"Guide loaded from the clipboard: {guide.title} ({len(guide.sections)} sections, "
                  f"{guide.char_count:,} characters)")

    @Slot(object, str)
    def on_guide_done(self, guide: Guide | None, err: str) -> None:
        self._busy(False)
        if guide is None:
            self.guide_status.setText(f"Fetch failed: {err}")
            self._log(f"Guide fetch failed: {err}")
            return
        if guide.structured is not None:  # the whole guide; Plan it narrows it down
            self.on_guide_queue(plan_from_guide(guide))
            return
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(guide.sections)} sections · {guide.char_count:,} chars")
        self._log(f"Guide loaded: {guide.title} ({len(guide.sections)} sections)")

    @Slot(object)
    def on_guide_queue(self, res: PlanResult) -> None:
        """A Leonida guide from Fetch or Find guides: load it and make its targets the queue."""
        self._busy(False)
        guide = res.guides[0]
        sg = guide.structured
        self.guide = guide
        self.guide_status.setText(f"{guide.title} · {len(sg.targets)} targets · {guide.source}")
        self._log(f"Leonida guide loaded: {guide.title} ({len(sg.targets)} targets, {guide.source})")
        if sg.game and not any(same_game(sg.game, g) for g in self._game_names()):
            self._log(f"NOTE: this guide is for {sg.game}, but the selected game is {self._game().name}.")
        if self.agent is not None:
            self._log("The queue was not changed because the agent is in use. Stop it, then press Fetch again "
                      "to queue this guide.")
        elif self._replace_queue_ok():
            self.on_plan_done(res)
        else:
            self._log("The queue was kept. Press Plan it to use this guide.")

    def _game_names(self) -> tuple[str, ...]:
        game = self._game()
        return tuple(dict.fromkeys(n for n in (game.name, game.guide_name) if n))

    def _replace_queue_ok(self) -> bool:
        unfinished = [t for t in self.queue.targets if not t.finished]
        return not unfinished or QMessageBox.question(
            self, "Replace queue?", f"The queue still has {len(unfinished)} unfinished target(s).\n\n"
            "Replace it with the new plan?") == QMessageBox.StandardButton.Yes

    def _searcher(self):
        """Guide search with the selected provider if it can search, else any saved Claude/OpenAI key.
        Returns (callable(query) -> SearchResult, provider name) or (None, "")."""
        order = [self._prov()] + [p for p in ("claude", "openai") if p != self._prov()]
        for prov in order:
            if not PROVIDERS[prov].can_search or not (secrets_store.load_key(prov)
                                                     or secrets_store.env_key_present(prov)):
                continue
            if prov == "claude":
                client = self._claude_client()
                if client is None:
                    continue
                model = self._model_id() if self._prov() == "claude" else DEFAULT_MODEL
                game = self._game().search_name
                return (lambda q: find_guides(client, q, game=game, model=model, pricing=estimate_cost)), "Claude"
            import openai
            client = openai.OpenAI(api_key=secrets_store.resolve_key("openai"), max_retries=1, timeout=120.0)
            game = self._game().search_name
            return (lambda q: find_guides_openai(client, q, game=game)), "OpenAI"
        return None, ""

    def _busy(self, busy: bool) -> None:
        for b in (self.plan_btn, self.find_btn, self.fetch_btn, self.paste_guide_btn):
            b.setEnabled(not busy)

    def on_find_guides(self) -> None:
        objective = self.objective.text().strip()
        if not objective:
            self._log("Enter an objective first, then Find guides.")
            return
        searcher, via = self._searcher()
        fetch_client = self._claude_client()
        games = self._game_names()
        self._busy(True)
        self.guide_status.setText("Looking for a Leonida guide on E-Arena…" if searcher is None
                                  else f"Searching guide sites (E-Arena first, then with {via})…")

        def work() -> None:
            try:
                match = find_leonida_guide(objective, games)  # free, before any paid search
                if match is not None:
                    self.bridge.guide_queue.emit(plan_from_guide(match.guide, match.targets))
                    return
                if searcher is None:
                    self.bridge.notice.emit("Find guides", "Guide search needs a Claude or OpenAI key (saved in "
                                            "the AI tab). Without one, paste a guide URL and press Fetch.")
                    return
                res = searcher(objective)
                for h in res.hits:
                    self.bridge.log.emit(f"  found [{h.site}] {h.title}\n    {h.url}")
                if not res.hits:
                    self.bridge.guide_done.emit(None, res.note)
                    return
                guides, errors = fetch_many(res.hits, limit=2, client=fetch_client, pricing=estimate_cost)
                for e in errors:
                    self.bridge.log.emit(f"  could not read {e}")
                self.bridge.log.emit(f"Guide search via {via}: {res.searches} search(es), est. ${res.cost_usd:.3f}")
                g = combine_guides(guides)
                self.bridge.guide_done.emit(g, "" if g else "found guides but none could be read")
            except Exception as exc:  # noqa: BLE001 - SDK errors differ per provider
                self.bridge.guide_done.emit(None, f"search failed: {exc}")

        threading.Thread(target=work, name="GuideSearch", daemon=True).start()

    def on_plan(self) -> None:
        request = self.achievement.text().strip()
        if not request and (self.guide is None or self.guide.structured is None):
            self._log("Type the achievement / trophy you want first.")
            return
        if self.agent is not None:
            QMessageBox.information(self, "Plan", "Stop the agent before planning a new achievement.")
            return
        if not self._replace_queue_ok():
            return
        guides = [self.guide] if self.guide is not None else []
        games = self._game_names()
        self._busy(True)
        self.queue_status.setText("Planning… (looking for a Leonida guide first)")

        def work() -> None:
            try:
                res = plan_without_ai(request, guides, games, lambda q: find_leonida_guide(q, games))
            except Exception as exc:  # noqa: BLE001 - never block the normal plan
                log.warning("Leonida guide lookup failed: %r", exc)
                res = None
            if res is not None:
                self.bridge.plan_done.emit(res)
            else:
                self.bridge.plan_needs_ai.emit(request)

        threading.Thread(target=work, name="GuideLookup", daemon=True).start()

    @Slot(str)
    def _plan_with_ai(self, request: str) -> None:
        """Second half of Plan it: search the guide sites and let the AI write the steps."""
        self._busy(False)
        self._refresh_queue()
        if self.agent is not None:
            self._log("Planning cancelled: the agent was started meanwhile.")
            return
        searcher, via = self._searcher()
        if searcher is None and self.guide is None:
            QMessageBox.information(self, "Plan it", "Finding guides needs a Claude or OpenAI key. With "
                                    f"{PROVIDERS[self._prov()].name} only: paste a guide URL, press Fetch, "
                                    "then Plan it - the plan is built from that guide.")
            return
        llm = self._make_brain()
        if llm is None:
            return
        guides = [self.guide] if self.guide is not None else []
        game_name = self._game().search_name
        fetch_client = self._claude_client()
        self._busy(True)
        self.queue_status.setText("Planning… (" + (f"searching guides with {via}, " if searcher else "")
                                  + f"building steps with {llm.model})")
        threading.Thread(target=lambda: self.bridge.plan_done.emit(plan_achievement(
            llm, request, searcher=searcher, game=game_name, guides=guides, fetch_client=fetch_client,
            pricing=estimate_cost,
            progress=self.bridge.plan_progress.emit)), name="Planner", daemon=True).start()

    @Slot(object)
    def on_plan_done(self, res: PlanResult) -> None:
        self._busy(False)
        if res.error or res.plan is None:
            self._log(f"Plan failed: {res.error}")
            self.queue_status.setText(f"Plan failed: {res.error}")
            return
        if self.agent is not None:  # started while the plan was being made
            self._log("Plan not used: the agent was started meanwhile. Stop it, then press Plan it again.")
            self._refresh_queue()
            return
        plan = res.plan
        self.queue = res.queue
        self._log(f"PLAN '{plan.achievement}': {plan.summary}"
                  + (f"\n  CAVEATS: {plan.caveats}" if plan.caveats else "")
                  + ("" if plan.autopilot_suitable else "\n  WARNING: parts of this probably need you to play.")
                  + "".join(f"\n  {i}. {t.name}" for i, t in enumerate(self.queue.targets, 1)))
        have = self.queue.recorded(self.store)
        if have:
            self._log(f"  {len(have)} of these are already in your records and will be skipped.")
        if res.guides:
            g = res.guides[0]
            self.guide = combine_guides(res.guides)
            self.url.setText(g.url)
            self.guide_status.setText(
                f"{g.title} · {len(self.queue)} of {len(g.structured.targets)} targets queued · {g.source}"
                if len(res.guides) == 1 and g.structured is not None else
                f"{len(res.guides)} guide(s): " + ", ".join(x.source for x in res.guides))
        if self.queue.targets:
            self.objective.setText(self.queue.targets[0].objective)
        self._refresh_queue()
        self._save_settings()

    def _selected_targets(self) -> list[Target]:
        rows = sorted({i.row() for i in self.queue_list.selectedIndexes()})
        return [self.queue.targets[r] for r in rows if r < len(self.queue.targets)]

    def on_queue_add(self) -> None:
        text = self.objective.text().strip()
        if not text:
            return
        self.queue.add(Target(objective=text, guide_urls=[self.url.text().strip()] if self.url.text().strip() else []))
        if self.guide is not None:
            self.queue.targets[-1].guide = self.guide
        self._refresh_queue()

    def on_queue_have(self) -> None:
        for t in self._selected_targets():
            t.status, t.note = "already_collected", "marked by you"
            self.store.mark(t.name, "already_collected", how="manual", kind=t.kind, uid=t.uid)
        self._refresh_queue()

    def on_queue_reset(self) -> None:
        for t in self._selected_targets():
            t.status, t.note = "pending", ""
            rec = self.store.get(t.name, t.uid)
            if rec is not None and rec.how == "manual":
                self.store.remove(t.name, t.uid)
        self._refresh_queue()

    def on_queue_remove(self) -> None:
        for t in self._selected_targets():
            self.queue.targets.remove(t)
        self._refresh_queue()

    def on_queue_clear(self) -> None:
        if self.queue.targets and QMessageBox.question(self, "Clear queue", "Remove every target from the "
                                                       "queue? (Your collected records are kept.)") \
                == QMessageBox.StandardButton.Yes:
            self.queue = MissionQueue()
            self._refresh_queue()

    @Slot()
    def _refresh_queue(self) -> None:
        self._show_no_ai()
        self.queue_list.clear()
        for t in self.queue.targets:
            self.queue_list.addItem(t.label())
            self.queue_list.item(self.queue_list.count() - 1).setToolTip(t.objective)
        c = self.queue.counts()
        rec = self.store.summary()
        if self.queue.targets:
            text = (f"{len(self.queue)} targets · {c.get('pending', 0) + c.get('active', 0)} to do · "
                    f"{c.get('collected', 0)} collected · {c.get('already_collected', 0)} already had · "
                    f"{c.get('not_found', 0)} not found")
        else:
            text = "Empty: Start runs the single objective above. Plan an achievement or Add objective to queue."
        text += f"\nYour records: {sum(rec.values())} done (" + (", ".join(f"{v} {k}" for k, v in rec.items())
                                                                 or "none yet") + ")"
        self.queue_status.setText(text)
        running = self.agent is not None
        for b in (self.q_add_btn, self.q_have_btn, self.q_reset_btn, self.q_remove_btn, self.q_clear_btn,
                  self.plan_btn):
            b.setEnabled(not running)

    def on_open_report(self) -> None:
        path = self._last_report
        if path is None:
            reports = sorted(REPORTS_DIR.glob("*/report.html")) if REPORTS_DIR.exists() else []
            path = reports[-1] if reports else None
        if path is None:
            self._log("No session report yet - one is written every time the agent stops.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def on_progress_report(self) -> None:
        self.store.load()
        path = progress_report(self.store)
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(path)))

    def _load_guides(self, urls: list[str]) -> Guide | None:
        """Agent's guide loader (planner worker thread): direct fetch, Claude web_fetch if blocked."""
        guides, errors = fetch_many([GuideHit(u, u) for u in urls], limit=2, client=self._fetch_client,
                                    pricing=self._track_cost)
        for e in errors:
            self.bridge.log.emit(f"  could not read {e}")
        return combine_guides(guides)

    def _nothing_says_where(self, target, objective: str, game: str) -> str:
        """Why the AI would have to look for a numbered item ('Letter Scrap #12') blindly, or "" when the
        objective, the guide, a note or the place list helps."""
        item = numbered_item(objective)
        if item is None or item[1] or place_notes(objective, game):
            return ""
        if target is not None and (target.location_hint or target.guide_urls):
            return ""
        guide = (target.guide if target is not None else None) or self.guide
        if guide is not None and covers(guide, objective):
            return ""
        notes = self.learned.notes_for(game, objective, mine_only=not self.use_learned.isChecked()) \
            if self.learned is not None else ""
        if notes and FAILED not in notes:
            return ""
        return (f"No guide is loaded, so nothing says where {item[0]} is." if guide is None
                else f"The loaded guide, '{guide.title[:80]}', does not mention {item[0]}.")
