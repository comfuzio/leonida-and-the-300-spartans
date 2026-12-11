"""guide_finder / achievement_planner against a fake Claude client (no network, no cost)."""

from types import SimpleNamespace as NS

import achievement_planner
import guide_finder
from achievement_planner import AchievementPlan, PlanStep, plan_achievement
from ai_providers import StructuredResult
from ign_scraper import parse_guide

USAGE = NS(input_tokens=1000, output_tokens=200, cache_read_input_tokens=0, cache_creation_input_tokens=0,
           server_tool_use=NS(web_search_requests=2))


class FakeMessages:
    def __init__(self, plan=None):
        self.plan = plan
        self.create_kwargs = None

    def create(self, **kw):
        self.create_kwargs = kw
        results = [NS(type="web_search_result", url="https://www.ign.com/wikis/gta-6/Letter_Scraps", title="IGN"),
                   NS(type="web_search_result", url="https://spam.example/x", title="spam"),
                   NS(type="web_search_result", url="https://www.powerpyx.com/gta-6-letters/", title="PowerPyx")]
        return NS(model="claude-sonnet-5-5", usage=USAGE, stop_reason="end_turn", content=[
            NS(type="server_tool_use"),
            NS(type="web_search_tool_result", content=results),
            NS(type="text", text="https://www.powerpyx.com/gta-6-letters/ | PowerPyx letters\n"
                                 "https://spam.example/x | not allowed\n"),
        ])

    def parse(self, **kw):
        return NS(model="claude-sonnet-5-5", usage=USAGE, stop_reason="end_turn", parsed_output=self.plan)


def test_find_guides_ranks_and_filters():
    client = NS(messages=FakeMessages())
    res = guide_finder.find_guides(client, "Letter Scrap #12", pricing=lambda m, u: 0.01)
    assert [h.url for h in res.hits] == ["https://www.powerpyx.com/gta-6-letters/",
                                         "https://www.ign.com/wikis/gta-6/Letter_Scraps"]
    assert res.searches == 2 and abs(res.cost_usd - 0.03) < 1e-9
    tool = client.messages.create_kwargs["tools"][0]
    assert tool["type"] == "web_search_20260318" and "ign.com" in tool["allowed_domains"]


class PolicyMessages(FakeMessages):
    """An organization whose web-search domain policy rejects our allowed_domains list."""

    def __init__(self):
        super().__init__()
        self.calls = []

    def create(self, **kw):
        import anthropic
        self.calls.append(kw)
        if "allowed_domains" in kw["tools"][0]:
            response = NS(status_code=400, headers={}, request=NS(method="POST", url="https://api.anthropic.com"))
            raise anthropic.BadRequestError(
                "400 `allowed_domains` contains domains that are not allowed by the organization's policy",
                response=response, body=None)
        return super().create(**kw)


def test_find_guides_retries_without_domains_under_org_policy():
    client = NS(messages=PolicyMessages())
    res = guide_finder.find_guides(client, "Letter Scrap #12")
    assert len(client.messages.calls) == 2 and "allowed_domains" not in client.messages.calls[1]["tools"][0]
    assert "Search only these guide sites" in client.messages.calls[1]["messages"][0]["content"]
    assert [h.url for h in res.hits][0] == "https://www.powerpyx.com/gta-6-letters/"  # spam still filtered
    assert all("spam.example" not in h.url for h in res.hits) and "limits web-search domains" in res.note


def test_plan_achievement_builds_queue(monkeypatch):
    guide = parse_guide("<article><h2>Letter Scrap #1</h2><p>" + "Behind the diner on Ocean Drive. " * 10
                        + "</p></article>", "https://www.powerpyx.com/gta-6-letters/")
    monkeypatch.setattr(achievement_planner, "fetch_many", lambda hits, limit=3, **kw: ([guide], []))
    plan = AchievementPlan(achievement="Paper Trail", summary="Collect letters", autopilot_suitable=True,
                           caveats="", steps=[
                               PlanStep(name="Letter Scrap #1", objective="Collect Letter Scrap #1", kind="collectible",
                                        location_hint="behind the diner on Ocean Drive",
                                        completion_signal="Letter Scrap 1/50",
                                        source_url="https://www.powerpyx.com/gta-6-letters/", character="")])
    llm = NS(model="any-model", currency="$",
             structured=lambda system, text, schema, effort: StructuredResult(plan, 0.02, "any-model"))
    searcher = lambda q: guide_finder.SearchResult([guide_finder.GuideHit(guide.url, "PowerPyx")], 0.01, 1)
    res = plan_achievement(llm, "Paper Trail", searcher=searcher)
    assert res.error is None and abs(res.cost_usd - 0.03) < 1e-9
    t = res.queue.targets[0]
    assert t.name == "Letter Scrap #1" and "Ocean Drive" in t.objective and t.guide is guide
    assert res.queue.title == "Paper Trail"


def test_plan_without_search_uses_loaded_guide():
    guide = parse_guide("<article><h2>Letter Scrap #1</h2><p>" + "Behind the diner. " * 20 + "</p></article>",
                        "https://www.ign.com/x")
    seen = {}

    def structured(system, text, schema, effort):
        seen["text"] = text
        return StructuredResult(AchievementPlan(achievement="A", summary="s", autopilot_suitable=True, caveats="",
                                                steps=[]), 0.0, "m")

    res = plan_achievement(NS(model="m", structured=structured), "A", searcher=None, guides=[guide])
    assert res.error is None and "Behind the diner" in seen["text"]
    res = plan_achievement(NS(model="m", structured=structured), "A", searcher=None, guides=[])
    assert "cannot search" in res.error
