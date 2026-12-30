"""Find walkthrough / collectible / trophy guides on the known guide sites.

Uses Claude's server-side web search tool restricted to the domains in ``guide_sources``,
so results only come from sites the scraper knows how to read. Claude also ranks the hits
(best guide for the exact item first). Costs one Claude call plus a few web searches.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

lazy import anthropic  # slow to load, and only needed with an AI

from guide_sources import all_domains, source_for, source_name
from ign_scraper import Guide, GuideError, fetch_guide
from leonida_guides import Match, find_for

log = logging.getLogger(__name__)

WEB_SEARCH_TOOL = "web_search_20260318"
_URL_RE = re.compile(r"https?://[^\s)\]>\"']+")


@dataclass
class GuideHit:
    url: str
    title: str

    @property
    def site(self) -> str:
        return source_name(self.url)


@dataclass
class SearchResult:
    hits: list[GuideHit]
    cost_usd: float
    searches: int
    note: str = ""


def find_leonida_guide(query: str, games: tuple[str, ...]) -> Match | None:
    """The free first step of every guide search: E-Arena's list of guides written for this app.
    Never raises; None means nothing there covers the request. No Claude client is passed on purpose."""
    return find_for(query, games, lambda url: fetch_guide(url, timeout=10.0))


def _web_search_tool(max_uses: int, restrict: bool = True) -> dict:
    tool = {"type": WEB_SEARCH_TOOL, "name": "web_search", "max_uses": max_uses}
    if restrict:
        tool["allowed_domains"] = all_domains()
    return tool


def _domain_policy_error(exc: Exception) -> bool:
    """An organization can limit which domains web search may use; then our allowed_domains list is
    rejected with a 400. Searching without the list (results are still filtered to known guide sites
    here) works under such a policy."""
    return isinstance(exc, anthropic.BadRequestError) and "allowed_domains" in str(exc)


def find_guides(client: anthropic.Anthropic, query: str, game: str = "GTA VI",
                model: str = "claude-sonnet-5-6", max_hits: int = 5, max_searches: int = 4,
                pricing: Callable[[str, object], float] | None = None) -> SearchResult:
    """Search the guide sites for ``query`` (an objective or an achievement/trophy name)."""
    try:
        return _find_guides(client, query, game, model, max_hits, max_searches, pricing, restrict=True)
    except anthropic.BadRequestError as exc:
        if not _domain_policy_error(exc):
            raise
        result = _find_guides(client, query, game, model, max_hits, max_searches, pricing, restrict=False)
        result.note = (result.note + " " if result.note else "") + (
            "(your Anthropic organization limits web-search domains, so Leonida searched without its site "
            "list and kept only known guide sites)")
        return result


def _find_guides(client, query, game, model, max_hits, max_searches, pricing, restrict: bool) -> SearchResult:
    prompt = _search_prompt(query, game, max_hits)
    if not restrict:
        prompt += " Search only these guide sites: " + ", ".join(all_domains()) + "."
    messages: list[dict] = [{"role": "user", "content": prompt}]
    seen: dict[str, GuideHit] = {}
    ranked_text = ""
    cost = 0.0
    searches = 0
    for _ in range(4):  # pause_turn continuations
        resp = client.messages.create(model=model, max_tokens=4000, messages=messages,
                                      tools=[_web_search_tool(max_searches, restrict)],
                                      output_config={"effort": "low"})
        if pricing is not None:
            cost += pricing(resp.model or model, resp.usage)
        stu = getattr(resp.usage, "server_tool_use", None)
        searches += getattr(stu, "web_search_requests", 0) or 0
        for block in resp.content:
            if block.type == "web_search_tool_result" and isinstance(block.content, list):
                for r in block.content:
                    url = getattr(r, "url", "")
                    if url and source_for(url) and url not in seen:
                        seen[url] = GuideHit(url, getattr(r, "title", "") or url)
            elif block.type == "text":
                ranked_text += block.text + "\n"
        if resp.stop_reason == "refusal":
            return SearchResult([], cost, searches, "Search declined by the model")
        if resp.stop_reason != "pause_turn":
            break
        messages = [messages[0], {"role": "assistant", "content": resp.content}]
    cost += searches * 0.01  # web search is billed $10 per 1,000 searches
    hits = _rank(ranked_text, seen, max_hits)
    return SearchResult(hits, cost, searches, "" if hits else "No guide found on the known sites")


def _search_prompt(query: str, game: str, max_hits: int) -> str:
    return (
        f"Find the best walkthrough, collectible-location or trophy/achievement guide pages for the game "
        f"{game} that explain exactly how to do this: {query!r}.\n"
        "Prefer pages that give precise locations (map position, landmarks, nearby streets) or step lists. "
        "Search more than one site if the first results are vague. When done, reply with ONLY a ranked list, "
        "best first, one per line, formatted as: URL | page title. At most "
        f"{max_hits} lines. If nothing relevant exists yet, reply NONE."
    )


def find_guides_openai(client, query: str, game: str = "GTA VI", model: str = "gpt-6-luna",
                       max_hits: int = 5) -> SearchResult:
    """Same as ``find_guides`` but with OpenAI's web search tool (for users on an OpenAI key)."""
    from ai_providers import openai_search
    found, cost, searches, text = openai_search(client, _search_prompt(query, game, max_hits), all_domains(),
                                                model=model, max_hits=max_hits)
    seen: dict[str, GuideHit] = {}
    for url, title in found:
        if source_for(url) and url not in seen:
            seen[url] = GuideHit(url, title or url)
    hits = _rank(text, seen, max_hits)
    return SearchResult(hits, cost, searches, "" if hits else "No guide found on the known sites")


def _rank(ranked_text: str, seen: dict[str, GuideHit], max_hits: int) -> list[GuideHit]:
    """Model's ranked 'URL | title' lines first (known sites only), then other hits it saw."""
    hits: list[GuideHit] = []
    for line in ranked_text.splitlines():
        m = _URL_RE.search(line)
        if not m:
            continue
        url = m.group(0).rstrip(".,;|")
        if not source_for(url) or any(h.url == url for h in hits):
            continue
        title = line.split("|", 1)[1].strip() if "|" in line else seen.get(url, GuideHit(url, url)).title
        hits.append(GuideHit(url, title))
    for url, hit in seen.items():  # anything the model saw but did not rank goes last
        if len(hits) >= max_hits:
            break
        if all(h.url != url for h in hits):
            hits.append(hit)
    return hits[:max_hits]


def fetch_many(hits: list[GuideHit], limit: int = 3, client: anthropic.Anthropic | None = None,
               pricing: Callable[[str, object], float] | None = None) -> tuple[list[Guide], list[str]]:
    """Fetch up to ``limit`` guides in parallel; returns (guides in rank order, error lines).
    With ``client``, pages that block scripts are fetched through Claude's web_fetch tool."""
    picked = hits[:limit]
    errors: list[str] = []

    def one(hit: GuideHit) -> Guide | None:
        try:
            return fetch_guide(hit.url, client=client, pricing=pricing)
        except GuideError as exc:
            errors.append(f"{hit.site}: {exc}")
        except Exception as exc:  # noqa: BLE001 - one bad site must not sink the rest
            errors.append(f"{hit.site}: {exc!r}")
        return None

    with ThreadPoolExecutor(max_workers=max(1, len(picked))) as pool:
        guides = list(pool.map(one, picked))
    return [g for g in guides if g is not None], errors
