from types import SimpleNamespace as NS

import pytest

import ign_scraper
from ign_scraper import GuideError, fetch_guide, parse_text_guide

PAGE = "# Letter Scraps\n\n## Letter Scrap #12\nBehind the diner on Ocean Drive.\n- Look under the bench\n"


class FetchClient:
    def __init__(self, result):
        self.result = result
        self.calls = 0
        self.messages = self

    def create(self, **kw):
        self.calls += 1
        assert kw["tools"][0]["type"] == "web_fetch_20260318"
        usage = NS(input_tokens=5000, output_tokens=5, cache_read_input_tokens=0, cache_creation_input_tokens=0)
        return NS(model="claude-haiku-5-5", usage=usage, stop_reason="end_turn",
                  content=[NS(type="web_fetch_tool_result", content=self.result), NS(type="text", text="DONE")])


def ok_result():
    doc = NS(title="IGN Letter Scraps", source=NS(type="text", data=PAGE))
    return NS(type="web_fetch_result", url="u", content=doc)


def blocked(url, timeout=20.0):
    err = GuideError("HTTP 403 fetching guide")
    err.status = 403
    raise err


def test_parse_text_guide_markdown():
    g = parse_text_guide(PAGE, "https://www.ign.com/x")
    assert [s.heading for s in g.sections] == ["Letter Scrap #12"]
    assert "- Look under the bench" in g.sections[0].lines


def test_blocked_site_falls_back_to_claude(monkeypatch):
    monkeypatch.setattr(ign_scraper, "_fetch_direct", blocked)
    client = FetchClient(ok_result())
    g = fetch_guide("https://www.ign.com/wikis/x", client=client)
    assert client.calls == 1 and g.title == "IGN Letter Scraps" and g.sections[0].heading == "Letter Scrap #12"


def test_blocked_without_client_still_raises(monkeypatch):
    monkeypatch.setattr(ign_scraper, "_fetch_direct", blocked)
    with pytest.raises(GuideError, match="403"):
        fetch_guide("https://www.ign.com/wikis/x")


def test_claude_fetch_error_reported(monkeypatch):
    monkeypatch.setattr(ign_scraper, "_fetch_direct", blocked)
    client = FetchClient(NS(type="web_fetch_tool_error", error_code="url_not_accessible"))
    with pytest.raises(GuideError, match="url_not_accessible"):
        fetch_guide("https://www.ign.com/wikis/x", client=client)


def test_not_allowed_explains_and_names_the_page(monkeypatch):
    monkeypatch.setattr(ign_scraper, "_fetch_direct", blocked)
    client = FetchClient(NS(type="web_fetch_tool_error", error_code="url_not_allowed"))
    with pytest.raises(GuideError) as err:
        fetch_guide("https://www.ign.com/wikis/gta-6/Ahol_Street_Art", client=client)
    msg = str(err.value)
    assert "Ahol_Street_Art" in msg and "url_not_allowed" in msg and "another guide site" in msg



def test_guide_from_clipboard_keeps_headings_from_browser_html():
    from ign_scraper import guide_from_clipboard, relevant_excerpt
    items = "".join(f"<h3>Letter Scrap #{i}</h3><p>Scrap {i} lies {'behind the motel' if i == 12 else 'somewhere'} "
                    f"{'x' * 400}.</p>" for i in range(1, 30))
    html = f"<html><body><nav>menu</nav><h1>Letter Scraps</h1><ul><li>Tip one</li></ul>{items}<script>x()</script></body></html>"
    g = guide_from_clipboard(html, "plain text fallback", url="https://www.ign.com/wikis/gta-6/x")
    assert g.title == "Letter Scraps" and g.url.endswith("/x")
    assert any(s.heading == "Letter Scrap #12" for s in g.sections)
    assert "menu" not in g.text and "x()" not in g.text
    assert "behind the motel" in relevant_excerpt(g, "Collect Letter Scrap #12")


def test_guide_from_clipboard_plain_text_and_errors():
    from ign_scraper import guide_from_clipboard
    text = "Ahol Street Art\n" + "\n".join(f"Piece {i}: on the wall near block {i}, {'y' * 300}" for i in range(60))
    g = guide_from_clipboard("", text)
    assert g.title == "Ahol Street Art" and len(g.sections) > 3  # long text without headings is chunked
    with pytest.raises(GuideError, match="Ctrl\\+A"):
        guide_from_clipboard("", "   ")
