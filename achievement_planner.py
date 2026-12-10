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

import anthropic
from pydantic import BaseModel, Field

from guide_finder import GuideHit, fetch_many, find_guides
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


def plan_achievement(client: anthropic.Anthropic, request: str, game: str = "GTA VI",
                     model: str = "claude-sonnet-5-5", effort: str = "medium",
                     pricing: Callable[[str, object], float] | None = None,
                     progress: Callable[[str], None] = lambda s: None) -> PlanResult:
    out = PlanResult(None, MissionQueue(title=request))

    def say(msg: str) -> None:
        out.log.append(msg)
        progress(msg)

    say(f"Searching guide sites for: {request}")
    try:
        found = find_guides(client, request, game=game, model=model, pricing=pricing)
    except anthropic.APIError as exc:
        out.error = f"Guide search failed: {exc}"
        return out
    out.cost_usd += found.cost_usd
    out.hits = found.hits
    if not found.hits:
        out.error = found.note or "No guides found"
        return out
    for h in found.hits:
        say(f"  found [{h.site}] {h.title}")

    guides, errors = fetch_many(found.hits, limit=3, client=client, pricing=pricing)
    for e in errors:
        say(f"  could not read {e}")
    if not guides:
        out.error = "Found guides but none could be read (sites may block scrapers)"
        return out
    out.guides = guides

    excerpts = "\n\n".join(f"<guide site=\"{g.source}\" url=\"{g.url}\">\n{relevant_excerpt(g, request, 9000)}\n"
                           f"</guide>" for g in guides)
    say(f"Planning with {model} from {len(guides)} guide(s)…")
    try:
        resp = client.messages.parse(
            model=model, max_tokens=16000, system=_SYSTEM,
            messages=[{"role": "user", "content": f"GAME: {game}\nREQUEST: {request}\n\n{excerpts}"}],
            output_format=AchievementPlan, output_config={"effort": effort})
    except anthropic.APIError as exc:
        out.error = f"Planning call failed: {exc}"
        return out
    if pricing is not None:
        out.cost_usd += pricing(resp.model or model, resp.usage)
    if resp.stop_reason == "refusal":
        out.error = "The model declined to plan this request"
        return out
    plan = resp.parsed_output
    if plan is None:
        out.error = "No parsable plan in the response"
        return out
    out.plan = plan
    out.queue = queue_from_plan(plan, guides)
    say(f"Plan: {len(plan.steps)} step(s) for '{plan.achievement}' (est. ${out.cost_usd:.3f})")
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
                   guide_urls=[s.source_url] if s.source_url else [])
        t.guide = by_url.get(s.source_url) or (guides[0] if guides else None)
        targets.append(t)
    return MissionQueue(targets, title=plan.achievement)
