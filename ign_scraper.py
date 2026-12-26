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

import leonida_guides
from guide_sources import source_by_key, source_for, source_name
from leonida_guides import StructuredGuide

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
    status: int | None = None  # HTTP status when the site refused
    empty: bool = False  # page fetched but no readable text (JS-rendered / interstitial)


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
    structured: StructuredGuide | None = None  # ordered target list (E-Arena's Leonida guides)

    @property
    def text(self) -> str:
        return f"# {self.title}\n\n" + "\n\n".join(s.text for s in self.sections)

    @property
    def char_count(self) -> int:
        return sum(len(s.text) for s in self.sections)

    @property
    def source(self) -> str:
        return source_name(self.url) if self.url else "guide"


def combine_guides(guides: list[Guide]) -> Guide | None:
    """Merge several guides (e.g. IGN + PowerPyx for the same item) into one sectioned guide.
    Section headings are prefixed with the site so Claude can weigh sources."""
    guides = [g for g in guides if g is not None]
    if not guides:
        return None
    if len(guides) == 1:
        return guides[0]
    sections = [GuideSection(f"[{g.source}] {s.heading}".strip(), list(s.lines))
                for g in guides for s in g.sections]
    return Guide(url=guides[0].url, title=" + ".join(f"{g.source}: {g.title}" for g in guides),
                 sections=sections)


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


_FAQ_HEADING = re.compile(r"^(?:[=\-*#~]{3,}\s*)?(?:\[?[A-Z0-9.]{1,6}\]?\s+)?[A-Z][A-Z0-9 '&:#/().,-]{3,}$")


def _parse_plain_text(text: str) -> list[GuideSection]:
    """GameFAQs-style ``<pre>`` FAQ: headings are ALL-CAPS lines or lines framed by ===/---."""
    sections: list[GuideSection] = [GuideSection("")]
    para: list[str] = []

    def flush() -> None:
        if para:
            sections[-1].lines.append(_clean(" ".join(para)))
            para.clear()

    for raw in text.splitlines():
        line = raw.strip()
        if not line or re.fullmatch(r"[=\-*#~_ ]{3,}", line):
            flush()
            continue
        if len(line) <= 70 and _FAQ_HEADING.match(line) and any(c.isalpha() for c in line):
            flush()
            sections.append(GuideSection(_clean(line.strip("=-*#~ "))))
        else:
            para.append(line)
    flush()
    return [s for s in sections if s.lines]


def _densest_block(soup: BeautifulSoup):
    """Fallback for unknown layouts: the element whose direct <p> children hold the most text."""
    best, best_len = None, 0
    for el in soup.find_all(["div", "section", "article", "main"]):
        n = sum(len(p.get_text(strip=True)) for p in el.find_all("p", recursive=False))
        if n > best_len:
            best, best_len = el, n
    return best if best_len > 200 else None


def parse_guide(html: str, url: str = "") -> Guide:
    soup = BeautifulSoup(html, "lxml")
    structured = leonida_guides.from_soup(soup, url)
    if structured is not None:
        prose = soup.select_one("article.leonida-guide .prose")  # route overview, missable warnings, tips
        return guide_from_structured(structured, _text_sections(prose) if prose is not None else [])
    title = _clean(soup.title.get_text()) if soup.title else url
    h1 = soup.find("h1")
    if h1:
        title = _clean(h1.get_text())

    src = source_for(url) if url else None
    if src is None and soup.select_one("article.leonida-guide") is not None:
        src = source_by_key("earena")  # a copy of the site on another host
    if src is not None and src.plain_text:
        for sel in src.selectors:
            el = soup.select_one(sel)
            if el is not None and len(el.get_text(strip=True)) > 200:
                pre = el.find("pre") or el
                sections = _parse_plain_text(pre.get_text("\n"))
                if sections:
                    return Guide(url=url, title=title, sections=sections)

    selectors = (src.selectors if src else ()) + _CONTENT_SELECTORS
    root = None
    for sel in selectors:
        cand = soup.select_one(sel)
        if cand is not None and len(cand.get_text(strip=True)) > 200:
            root = cand
            if sel != "body":
                break
    dense = _densest_block(soup)
    if root is None or (root.name == "body" and dense is not None):
        root = dense or root
    if root is None:
        raise GuideError("No readable content found on page")
    for sel in src.drop if src else ():
        for tag in root.select(sel):
            tag.decompose()
    sections = _text_sections(root)
    if not sections:
        raise GuideError("Page parsed but contained no walkthrough text (JS-rendered or blocked?)")
    return Guide(url=url, title=title, sections=sections)


def _text_sections(root) -> list[GuideSection]:
    """Headings and their paragraphs / list items, in page order."""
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
    return [s for s in sections if s.lines]


MAX_PROSE_CHARS = 20_000


def guide_from_structured(sg: StructuredGuide, prose: list[GuideSection] | None = None) -> Guide:
    """A Leonida guide as a normal guide (one section per target), so excerpts and reports work as usual."""
    sections = [GuideSection("", [sg.intro])] if sg.intro else []
    used = 0
    for s in prose or []:  # before the targets, like on the page
        used += len(s.text)
        if used > MAX_PROSE_CHARS:
            break
        sections.append(s)
    for t in sg.targets:
        lines = [f"Where: {t.where}" if t.where else "",
                 f"Done when the game shows: {t.completion_signal}" if t.completion_signal else "",
                 f"Character: {t.character}" if t.character else "", *t.image_notes]
        sections.append(GuideSection(t.name, [ln for ln in lines if ln] or [t.kind]))
    return Guide(url=sg.url, title=sg.title, sections=sections, structured=sg)


def parse_text_guide(text: str, url: str = "", title: str = "") -> Guide:
    """Guide from plain/markdown text (what Claude's web_fetch returns): '#' lines are headings."""
    if not any(ln.lstrip().startswith("#") for ln in text.splitlines()):
        sections = _parse_plain_text(text)
    else:
        sections = [GuideSection("")]
        for raw in text.splitlines():
            line = raw.strip()
            if not line:
                continue
            if line.startswith("#"):
                head = _clean(line.lstrip("#"))
                if head:
                    sections.append(GuideSection(head))
                    title = title or head
                continue
            if re.match(r"^[-*•]\s+", line):
                line = "- " + line[2:].strip()
            elif re.match(r"^\d+[.)]\s+", line):
                line = "- " + line
            sections[-1].lines.append(_clean(line))
        sections = [s for s in sections if s.lines]
    if not sections:
        raise GuideError("Fetched page contained no walkthrough text")
    return Guide(url=url, title=title or url, sections=sections)


MAX_PASTE_CHARS = 2_000_000
_CHUNK = 1500


def guide_from_clipboard(html: str, text: str, url: str = "") -> Guide:
    """A guide from what the user copied in their own browser (Ctrl+A, Ctrl+C on the guide page).
    Browsers put both HTML and plain text on the clipboard; the HTML keeps the headings, which lets
    Leonida pick the right section ("#12") later. Plain text without headings is cut into chunks."""
    md = ""
    if html and len(html) <= MAX_PASTE_CHARS * 4:
        soup = BeautifulSoup(html, "lxml")
        for tag in soup(list(_STRIP_TAGS)):
            tag.decompose()
        for level in range(1, 5):
            for h in soup.find_all(f"h{level}"):
                h.replace_with(f"\n{'#' * level} {_clean(h.get_text(' '))}\n")
        for li in soup.find_all("li"):
            li.insert(0, "- ")
        md = soup.get_text("\n")
    body = md if md.strip() else (text or "")
    body = body[:MAX_PASTE_CHARS]
    if len(body.strip()) < 40:
        raise GuideError("The clipboard holds no guide text. Open the guide page in your browser, press "
                         "Ctrl+A then Ctrl+C, and try again.")
    lines = [_clean(ln) for ln in body.splitlines() if ln.strip()]
    first = lines[0]
    if any(ln.startswith("#") for ln in lines):
        return parse_text_guide("\n".join(lines), url, title="" if first.startswith("#") else first[:120])
    # No headings (plain text): keep the lines and cut them into parts so the right part can be picked.
    chunks: list[GuideSection] = []
    size = _CHUNK + 1
    for ln in lines[1:] or lines:
        if size > _CHUNK:
            chunks.append(GuideSection(f"Part {len(chunks) + 1}"))
            size = 0
        chunks[-1].lines.append(ln)
        size += len(ln)
    return Guide(url=url, title=first[:120], sections=chunks)


# Statuses that usually mean "bot protection", where fetching through Claude still works.
_BLOCKED = {401, 403, 406, 429, 451, 503}
WEB_FETCH_TOOL = "web_fetch_20260318"
FETCH_MODEL = "claude-haiku-5-5"  # the page text is input tokens; Haiku keeps a fetch to ~a cent


_FETCH_ERRORS = {
    "url_not_allowed": "that site does not let AI fetchers read it, or the address is not a public page. "
                       "Open it in your browser, press Ctrl+A then Ctrl+C, and use Paste guide - or use "
                       "another guide site (Mission tab -> Find guides).",
    "url_not_accessible": "the page could not be reached (wrong address, removed, or blocked). Check the link "
                          "in a browser.",
    "too_many_requests": "too many fetches right now - wait a minute and try again.",
    "unsupported_content_type": "that address is not a web page Leonida can read (e.g. a video or PDF).",
}


def fetch_guide_via_claude(client, url: str, model: str = FETCH_MODEL, max_content_tokens: int = 40000,
                           pricing=None) -> tuple[Guide, float]:
    """Fetch a page with Claude's server-side web_fetch tool (runs on Anthropic's side, so sites that
    block scripts usually still answer). Returns (guide, estimated USD)."""
    import anthropic  # local: keeps the scraper importable without the SDK in tests

    tool = {"type": WEB_FETCH_TOOL, "name": "web_fetch", "max_uses": 1, "max_content_tokens": max_content_tokens}
    messages = [{"role": "user", "content": f"Use the web_fetch tool to fetch {url} . After it returns, "
                                            "reply with the single word DONE."}]
    cost = 0.0
    try:
        for _ in range(3):  # pause_turn continuations
            resp = client.messages.create(model=model, max_tokens=1024, messages=messages, tools=[tool])
            if pricing is not None:
                cost += pricing(resp.model or model, resp.usage)
            for block in resp.content:
                if block.type != "web_fetch_tool_result":
                    continue
                result = block.content
                if getattr(result, "type", "") != "web_fetch_result":
                    code = getattr(result, "error_code", "error")
                    raise GuideError(f"Claude could not fetch {url} ({code}): " + _FETCH_ERRORS.get(
                        code, "try again later or use another guide site."))
                doc = result.content
                src = doc.source
                if getattr(src, "type", "") != "text":
                    raise GuideError("Claude web fetch returned a non-text document (PDF?)")
                return parse_text_guide(src.data, url, doc.title or ""), cost
            if resp.stop_reason != "pause_turn":
                break
            messages = [messages[0], {"role": "assistant", "content": resp.content}]
    except anthropic.APIError as exc:
        raise GuideError(f"Claude web fetch error: {exc}") from exc
    raise GuideError("Claude did not fetch the page")


def fetch_guide(url: str, timeout: float = 20.0, client=None, pricing=None) -> Guide:
    """Fetch and parse a guide. With an Anthropic ``client``, pages that block scripts (HTTP 403 etc.)
    or that render with JavaScript are fetched through Claude's web_fetch tool instead."""
    try:
        return _fetch_direct(url, timeout)
    except GuideError as exc:
        status = getattr(exc, "status", None)
        if leonida_guides.is_json_url(url):
            raise  # a data file: there is no page text for Claude to read
        if client is None or not (status in _BLOCKED or getattr(exc, "empty", False)):
            raise
        guide, _ = fetch_guide_via_claude(client, url.strip(), pricing=pricing)
        return guide


MAX_PAGE_BYTES = 16_000_000


def _parse_json_guide(text: str, url: str) -> Guide:
    """A guide served as JSON instead of a page."""
    fmt = leonida_guides.document_format(text)
    if fmt == leonida_guides.INDEX_FORMAT:
        raise GuideError("That address is the list of all Leonida guides. Open one of them and paste its address")
    if fmt != leonida_guides.GUIDE_FORMAT:
        raise GuideError("That address is a data file, not a guide Leonida can read")
    try:
        return guide_from_structured(leonida_guides.from_json(text, url))
    except leonida_guides.FormatError as exc:
        raise GuideError(f"This Leonida guide could not be read: {exc}") from exc


def _fetch_direct(url: str, timeout: float = 20.0, page_retry: bool = True) -> Guide:
    parsed = urlparse(url.strip())
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise GuideError("Enter a full http(s) URL")
    headers = {"User-Agent": USER_AGENT, "Accept-Language": "en-US,en;q=0.9",
               "Accept": "text/html,application/xhtml+xml"}
    try:
        with httpx.Client(headers=headers, follow_redirects=True, timeout=timeout) as client:
            text, final_url = leonida_guides.read_capped(client, url.strip(), MAX_PAGE_BYTES)
    except httpx.HTTPStatusError as exc:
        err = GuideError(f"HTTP {exc.response.status_code} fetching guide")
        err.status = exc.response.status_code
        raise err from exc
    except httpx.HTTPError as exc:
        raise GuideError(f"Network error fetching guide: {exc}") from exc
    except leonida_guides.FormatError as exc:
        raise GuideError(str(exc)) from exc
    if leonida_guides.is_json_url(final_url) or leonida_guides.document_format(text):
        try:
            return _parse_json_guide(text, final_url)
        except GuideError:
            if not (page_retry and leonida_guides.is_json_url(final_url)):
                raise
        # A newer format version: the page itself is still readable as text.
        return _fetch_direct(leonida_guides.page_url(final_url), timeout, page_retry=False)
    try:
        return parse_guide(text, final_url)
    except GuideError as exc:
        exc.empty = True  # JS-rendered / interstitial page
        raise


def _keywords(objective: str) -> tuple[set[str], set[str]]:
    words = {w for w in re.findall(r"[a-z]{3,}", objective.lower()) if w not in _STOPWORDS}
    numbers = set(re.findall(r"\d+", objective))
    return words, numbers


_ITEM = re.compile(r"((?:[A-Za-z][A-Za-z'’-]*\s+){1,4})(#\s*|no\.?\s+|number\s+)(\d+)\b", re.I)


def numbered_item(objective: str) -> tuple[str, str] | None:
    """('Letter Scrap #12', what the objective says besides it) for an objective about one numbered item."""
    m = _ITEM.search(objective)
    if m is None or not objective.isascii():
        return None
    words = [w for w in m[1].split() if w.lower() not in _STOPWORDS]
    if not words:
        return None
    rest = re.findall(r"[a-z]{3,}", (objective[:m.start()] + " " + objective[m.end():]).lower())
    return f"{' '.join(words)} #{m[3]}", " ".join(w for w in rest if w not in _STOPWORDS)


def covers(guide: Guide, objective: str) -> bool:
    """False only when the objective is about a numbered item ('Letter Scrap #12') of a kind that the guide
    never mentions: the wrong page. The number itself may be missing (plain lists have none)."""
    item = numbered_item(objective)
    if item is None or guide.structured is not None:
        return True
    words = [w.lower().rstrip("s") for w in item[0].split()[:-1]]
    texts = [guide.title, guide.url.replace("-", " ").replace("_", " ")]
    for s in guide.sections:
        texts += [s.heading, *s.lines]
    return any(all(w in t for w in words) for t in map(str.lower, texts))


def relevant_excerpt(guide: Guide | None, objective: str, max_chars: int = 6000) -> str:
    """Best-matching sections for the objective (whole guide if it is short)."""
    if guide is None:
        return ""
    if not covers(guide, objective):  # the wrong page: thousands of useless characters with every AI call
        return f"(The loaded guide, '{guide.title[:80]}', says nothing about {numbered_item(objective)[0]}.)"
    if guide.char_count <= max_chars:
        return guide.text
    words, numbers = _keywords(objective)

    def score(sec: GuideSection) -> float:
        body = sec.text.lower()
        s = sum(body.count(w) for w in words) + 3 * sum(w in sec.heading.lower() for w in words)
        if len(sec.heading) > 3 and sec.heading.lower() in objective.lower():
            s += 50  # the section is named after the target (also works for names in other alphabets)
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
