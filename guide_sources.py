"""Registry of walkthrough / collectible / trophy-guide sites Leonida knows how to read.

Each source lists its domains (also used to restrict guide searches to trusted sites) and
the CSS selectors that hold the article body on that site. Unknown sites still work: the
scraper falls back to generic selectors and then to "the block with the most paragraph text".

Add a site by appending a ``GuideSource``. Selectors are tried in order; the first one that
holds a reasonable amount of text wins.
"""

from __future__ import annotations

from dataclasses import dataclass
from urllib.parse import urlparse


@dataclass(frozen=True)
class GuideSource:
    key: str
    name: str
    domains: tuple[str, ...]
    selectors: tuple[str, ...] = ()
    kind: str = "wiki"  # wiki | trophy | article | faq
    plain_text: bool = False  # body is a <pre> text FAQ (GameFAQs)
    drop: tuple[str, ...] = ()  # blocks inside the body that are not guide text (comments, share buttons)
    web_search: bool = True  # False: leave it out of the paid web search's site list


SOURCES: tuple[GuideSource, ...] = (
    # Leonida guides are found through E-Arena's own free index (leonida_guides.py). The site refuses AI
    # crawlers outside /leonida, and one refused domain can make a whole web search fail, so it is not listed there.
    GuideSource("earena", "E-Arena", ("e-arena.eu", "e-arena.gr"),
                (".leonida-guide .article-main", ".article-main", "article"),
                drop=(".comments", ".reactions", ".author-box", ".social", ".ea-slot", ".ea-spot", ".article-foot",
                      ".leonida-images", ".leonida-tags"), web_search=False),
    GuideSource("ign", "IGN", ("ign.com",),
                ('[data-cy="wiki-page"]', '[data-cy="article-content"]', ".wiki-page", "article")),
    GuideSource("powerpyx", "PowerPyx", ("powerpyx.com",),
                (".entry-content", "article .post-content", "article"), kind="trophy"),
    GuideSource("psnprofiles", "PSNProfiles", ("psnprofiles.com",),
                (".guide-page", "#guide", ".section-holder", "#content"), kind="trophy"),
    GuideSource("pst", "PlayStationTrophies", ("playstationtrophies.org",),
                (".walkthrough", ".article-body", ".content-body", "article"), kind="trophy"),
    GuideSource("truetrophies", "TrueTrophies / TrueAchievements",
                ("truetrophies.com", "trueachievements.com"),
                ("#walkthrough", ".walkthrough", ".achievement-guide", ".guide", "main"), kind="trophy"),
    GuideSource("fandom", "Fandom wiki (GTA Wiki)", ("fandom.com",),
                (".mw-parser-output", "#mw-content-text")),
    GuideSource("gtabase", "GTABase", ("gtabase.com",),
                (".article-content", ".item-page", "article", "main")),
    GuideSource("gamefaqs", "GameFAQs", ("gamefaqs.gamespot.com",),
                ("#faqtext", ".faqtext", ".ffaq", "#faqwrap"), kind="faq", plain_text=True),
    GuideSource("game8", "Game8", ("game8.co",),
                (".archive-style-wrapper", ".p-entry__body", "article")),
    GuideSource("gamerant", "Game Rant", ("gamerant.com",), (".article-body", "#article-body", "article"),
                kind="article"),
    GuideSource("thegamer", "TheGamer", ("thegamer.com",), (".article-body", "#article-body", "article"),
                kind="article"),
    GuideSource("eurogamer", "Eurogamer", ("eurogamer.net",), (".article_body", ".article_body_content",
                                                              "article"), kind="article"),
    GuideSource("polygon", "Polygon", ("polygon.com",), (".duet--article--article-body-component",
                                                        ".c-entry-content", "article"), kind="article"),
    GuideSource("gamesradar", "GamesRadar+", ("gamesradar.com",), ("#article-body", ".article-body",
                                                                  "article"), kind="article"),
    GuideSource("pushsquare", "Push Square", ("pushsquare.com",), (".body", ".article-body", "article"),
                kind="article"),
    GuideSource("dexerto", "Dexerto", ("dexerto.com",), (".article-body", "article"), kind="article"),
    GuideSource("rpsite", "Rock Paper Shotgun", ("rockpapershotgun.com",), (".article_body", "article"),
                kind="article"),
)

GENERIC_SELECTORS: tuple[str, ...] = ('[data-cy="wiki-page"]', '[data-cy="article-content"]', ".entry-content",
                                      ".mw-parser-output", ".article-body", "article", "main", "#content")


def _host(url: str) -> str:
    host = urlparse(url).netloc.lower()
    return host[4:] if host.startswith("www.") else host


def source_for(url: str) -> GuideSource | None:
    host = _host(url)
    for src in SOURCES:
        if any(host == d or host.endswith("." + d) for d in src.domains):
            return src
    return None


def source_by_key(key: str) -> GuideSource:
    return next(s for s in SOURCES if s.key == key)


def all_domains() -> list[str]:
    """Domains for the paid web search."""
    return [d for src in SOURCES if src.web_search for d in src.domains]


def source_name(url: str) -> str:
    src = source_for(url)
    return src.name if src else _host(url)
