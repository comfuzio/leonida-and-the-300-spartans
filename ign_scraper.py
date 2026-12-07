"""Fetch a walkthrough/collectible guide page (IGN or similar) as clean, sectioned text.

Uses ``httpx2`` (the maintained httpx successor the Anthropic SDK already depends
on) + BeautifulSoup/lxml. ``relevant_excerpt`` picks the sections that best match
the current objective so only what matters is sent to Claude.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from urllib.parse import urlparse

import httpx2 as httpx
from bs4 import BeautifulSoup

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/140.0 Safari/537.36"
)
_STRIP_TAGS = ("script", "style", "noscript", "nav", "aside", "footer", "header", "form",
               "iframe", "svg", "button", "figure")
_CONTENT_SELECTORS = ('[data-cy="wiki-page"]', '[data-cy="article-content"]', "article",
                      "main", "#content", "body")
_STOPWORDS = {"the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "with", "at", "by",
              "from", "following", "follow", "guide", "ign", "collect", "find", "get", "gta", "vi"}


class GuideError(RuntimeError):
    pass


@dataclass
class GuideSection:
    heading: str
    lines: list[str] = field(default_factory=list)

    @property
    def text(self) -> str:
        return (f"## {self.heading}\n" if self.heading else "") + "\n".join(self.lines)


@dataclass
class Guide:
    url: str
    title: str
    sections: list[GuideSection]

    @property
    def text(self) -> str:
        return f"# {self.title}\n\n" + "\n\n".join(s.text for s in self.sections)

    @property
    def char_count(self) -> int:
        return sum(len(s.text) for s in self.sections)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def parse_guide(html: str, url: str = "") -> Guide:
    soup = BeautifulSoup(html, "lxml")
    title = _clean(soup.title.get_text()) if soup.title else url
    h1 = soup.find("h1")
    if h1:
        title = _clean(h1.get_text())

    root = None
    for sel in _CONTENT_SELECTORS:
        root = soup.select_one(sel)
        if root is not None and len(root.get_text(strip=True)) > 200:
            break
    if root is None:
        raise GuideError("No readable content found on page")
    for tag in root.find_all(_STRIP_TAGS):
        tag.decompose()

    sections: list[GuideSection] = [GuideSection("")]
    seen: set[str] = set()
    for el in root.find_all(["h2", "h3", "h4", "p", "li", "td"]):
        # Skip containers whose text we will also see via a nested block element.
        if el.name in ("li", "td") and el.find(["p", "li"]):
            continue
        text = _clean(el.get_text(" "))
        if not text or len(text) < 3 or text in seen:
            continue
        seen.add(text)
        if el.name in ("h2", "h3", "h4"):
            sections.append(GuideSection(text))
        else:
            sections[-1].lines.append(("- " if el.name == "li" else "") + text)
    sections = [s for s in sections if s.lines]
    if not sections:
        raise GuideError("Page parsed but contained no walkthrough text (JS-rendered or blocked?)")
    return Guide(url=url, title=title, sections=sections)


def fetch_guide(url: str, timeout: float = 20.0) -> Guide:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise GuideError("Enter a full http(s) URL")
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9",
               "Accept": "text/html,application/xhtml+xml"}
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout) as client:
            resp = client.get(url.strip())
            resp.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise GuideError(f"HTTP {exc.response.status_code} fetching guide") from exc
    except httpx.HTTPError as exc:
        raise GuideError(f"Network error fetching guide: {exc}") from exc
    return parse_guide(resp.text, str(resp.url))


def _keywords(objective: str) -> tuple[set[str], set[str]]:
    words = {w for w in re.findall(r"[a-z]{3,}", objective.lower()) if w not in _STOPWORDS}
    numbers = set(re.findall(r"\d+", objective))
    return words, numbers


def relevant_excerpt(guide: Guide | None, objective: str, max_chars: int = 6000) -> str:
    """Best-matching sections for the objective (whole guide if it is short)."""
    if guide is None:
        return ""
    if guide.char_count <= max_chars:
        return guide.text
    words, numbers = _keywords(objective)

    def score(sec: GuideSection) -> float:
        body = sec.text.lower()
        s = sum(body.count(w) for w in words) + 3 * sum(w in sec.heading.lower() for w in words)
        for n in numbers:  # "#12" / "No. 12" / "12." are strong signals
            if re.search(rf"(?:#|no\.?\s*|number\s*)?\b{n}\b", sec.heading, re.I):
                s += 25
            s += 4 * len(re.findall(rf"(?:#|no\.?\s*)\s*{n}\b", body))
        return s

    ranked = sorted(range(len(guide.sections)), key=lambda i: score(guide.sections[i]), reverse=True)
    chosen: list[int] = []
    used = 0
    for i in ranked:
        t = guide.sections[i].text
        if used + len(t) > max_chars and chosen:
            continue
        chosen.append(i)
        used += len(t)
        if used >= max_chars:
            break
    parts = [guide.sections[i].text[:max_chars] for i in sorted(chosen)]  # keep page order
    return f"# {guide.title} (excerpt)\n\n" + "\n\n".join(parts)
