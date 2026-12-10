"""'Get me this achievement': find guides for a trophy/achievement and turn them into a mission queue.

1. ``guide_finder.find_guides`` searches the known guide sites (Claude web search).
2. The top pages are fetched and the sections relevant to the request are kept.
3. Claude reads them and returns a validated ``AchievementPlan``: ordered, concrete steps the
   autopilot can execute one by one (each with its own objective, location hint and the
   on-screen signal that confirms it), plus caveats when part of it needs a human.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from guide_finder import GuideHit, SearchResult, fetch_many
from ign_scraper import Guide, relevant_excerpt
from missions import MissionQueue, Target

log = logging.getLogger(__name__)


class PlanStep(BaseModel):
    name: str = Field(description="Short unique name of the item/step as the game names it, e.g. "
                                  "'Letter Scrap #12' or 'Win the Vice Beach street race'.")
    objective: str = Field(description="One-sentence instruction for the autopilot for THIS step only.")
    kind: Literal["collectible", "mission", "activity", "travel", "other"]
    location_hint: str = Field(description="Where it is: area, landmarks, streets, map position, as "
                                           "the guide describes it. Empty if not location based.")
    completion_signal: str = Field(description="What appears on screen when this step is done, e.g. "
                                               "'Letter Scrap 12/50 toast'.")
    source_url: str = Field(description="Guide URL this step came from, or empty.")
    character: str = Field(description="Playable character this step needs if the guide says so (e.g. one of "
                                       "the protagonists); empty if any character can do it.")


class AchievementPlan(BaseModel):
    achievement: str = Field(description="Official trophy/achievement name if known, else the request.")
    summary: str = Field(description="Two or three sentences: what it requires and the route taken.")
    autopilot_suitable: bool = Field(description="False if it mostly needs skilled play, online play or "
                                                 "choices a human should make.")
    caveats: str = Field(description="Missable warnings, prerequisites, parts that need a human. Empty if none.")
    steps: list[PlanStep] = Field(description="Ordered steps; for collectible sets, one step per item, "
                                              "in an efficient travel order.")


_SYSTEM = """\
You plan trophy/achievement runs for an autopilot that plays a single-player open-world game through \
a virtual controller. It can drive, use the map, set waypoints, use the game's autodrive, walk and \
press on-screen prompts; it is weak at combat, precise platforming and timed challenges.

Using ONLY the guide excerpts given (never invent locations), produce an ordered list of concrete \
steps. One step per collectible for collectible sets; keep the guide's numbering in names \
(e.g. 'Letter Scrap #12'). Order steps to minimise travel. If the guides disagree, prefer the one with \
more precise location detail and say so in caveats. If the guides do not cover the request, return \
no steps and explain in caveats.\
"""


@dataclass
class PlanResult:
    plan: AchievementPlan | None
    queue: MissionQueue
    hits: list[GuideHit] = field(default_factory=list)
    guides: list[Guide] = field(default_factory=list)
    cost_usd: float = 0.0
    log: list[str] = field(default_factory=list)
    error: str | None = None


Searcher = Callable[[str], SearchResult]


def plan_achievement(llm, request: str, searcher: Searcher | None = None, game: str = "GTA VI",
                     effort: str = "medium", guides: list[Guide] | None = None, fetch_client=None,
                     pricing: Callable[[str, object], float] | None = None,
                     progress: Callable[[str], None] = lambda s: None) -> PlanResult:
    """``llm``: any provider brain with ``structured()`` (see ai_providers). ``searcher(query)`` finds
    guide pages; without one, the already loaded ``guides`` are used. ``fetch_client``: optional Claude
    client for pages that block scripts."""
    out = PlanResult(None, MissionQueue(title=request))

    def say(msg: str) -> None:
        out.log.append(msg)
        progress(msg)

    guides = [g for g in (guides or []) if g is not None]
    if searcher is not None:
        say(f"Searching guide sites for: {request}")
        try:
            found = searcher(request)
        except Exception as exc:  # noqa: BLE001 - SDK errors differ per provider
            found = None
            say(f"Guide search failed: {exc}")
        if found is not None:
            out.cost_usd += found.cost_usd
            out.hits = found.hits
            for h in found.hits:
                say(f"  found [{h.site}] {h.title}")
            fetched, errors = fetch_many(found.hits, limit=3, client=fetch_client, pricing=pricing)
            for e in errors:
                say(f"  could not read {e}")
            guides = fetched + [g for g in guides if all(g.url != f.url for f in fetched)]
    if not guides:
        out.error = ("No readable guide found. Paste a guide URL and press Fetch, then Plan it again"
                     if searcher is not None else
                     "This AI provider cannot search the web: paste a guide URL, press Fetch, then Plan it")
        return out
    out.guides = guides

    excerpts = "\n\n".join(f"<guide site=\"{g.source}\" url=\"{g.url}\">\n{relevant_excerpt(g, request, 9000)}\n"
                           f"</guide>" for g in guides)
    say(f"Planning with {llm.model} from {len(guides)} guide(s)…")
    res = llm.structured(_SYSTEM, f"GAME: {game}\nREQUEST: {request}\n\n{excerpts}", AchievementPlan, effort)
    out.cost_usd += res.cost
    if res.error or res.obj is None:
        out.error = f"Planning call failed: {res.error or 'no plan returned'}"
        return out
    plan = res.obj
    out.plan = plan
    out.queue = queue_from_plan(plan, guides)
    say(f"Plan: {len(plan.steps)} step(s) for '{plan.achievement}' (est. {getattr(llm, 'currency', '$')}"
        f"{out.cost_usd:.3f})")
    return out

def queue_from_plan(plan: AchievementPlan, guides: list[Guide]) -> MissionQueue:
    by_url = {g.url: g for g in guides}
    targets = []
    for s in plan.steps:
        objective = s.objective
        if s.location_hint and s.location_hint.lower() not in objective.lower():
            objective += f" Location: {s.location_hint}"
        t = Target(objective=objective, name=s.name, kind=s.kind if s.kind != "travel" else "other",
                   location_hint=s.location_hint, completion_signal=s.completion_signal,
                   guide_urls=[s.source_url] if s.source_url else [], character=s.character.strip())
        t.guide = by_url.get(s.source_url) or (guides[0] if guides else None)
        targets.append(t)
    return MissionQueue(targets, title=plan.achievement)
