from guide_sources import all_domains, source_for, source_name
from ign_scraper import combine_guides, parse_guide, relevant_excerpt

LOREM = "The scrap lies on the bench behind the diner, next to the blue dumpster. " * 6


def test_source_lookup():
    assert source_for("https://www.ign.com/wikis/x").key == "ign"
    assert source_for("https://gta.fandom.com/wiki/Letter").key == "fandom"
    assert source_for("https://www.powerpyx.com/gta-6-trophy-guide/").key == "powerpyx"
    assert source_for("https://example.org/x") is None
    assert source_name("https://example.org/x") == "example.org"
    assert "psnprofiles.com" in all_domains()


def test_site_selector_wins_over_sidebar():
    html = f"""<html><head><title>T</title></head><body>
    <div class="sidebar"><p>{'Ad text ' * 60}</p></div>
    <div class="entry-content"><h1>GTA 6 Trophy Guide</h1><h2>Letter Scrap #12</h2><p>{LOREM}</p>
    <h2>Letter Scrap #13</h2><p>Under the pier at Vice Beach, on a wooden post near the lifeguard tower.</p></div>
    </body></html>"""
    g = parse_guide(html, "https://www.powerpyx.com/guide")
    assert [s.heading for s in g.sections] == ["Letter Scrap #12", "Letter Scrap #13"]
    assert "Ad text" not in g.text


def test_unknown_site_uses_densest_block():
    html = f"""<html><body><div id="nav"><p>Home</p></div>
    <div class="post"><h2>Location</h2><p>{LOREM}</p><p>{LOREM}</p></div></body></html>"""
    g = parse_guide(html, "https://someblog.example/guide")
    assert g.sections[0].heading == "Location"


def test_gamefaqs_plain_text():
    faq = ("=====================\nLETTER SCRAPS\n=====================\n"
           "Scrap 1 is behind the diner on Ocean Drive.\nIt glows at night.\n\n"
           "MISSABLE TROPHIES\n" + "Do not skip the boat mission, it locks the trophy forever. " * 5)
    html = f"<html><body><div id='faqtext'><pre>{faq}</pre></div></body></html>"
    g = parse_guide(html, "https://gamefaqs.gamespot.com/ps5/1/faqs/2")
    heads = [s.heading for s in g.sections]
    assert "LETTER SCRAPS" in heads and "MISSABLE TROPHIES" in heads
    assert "behind the diner" in g.sections[heads.index("LETTER SCRAPS")].text


def test_combine_and_excerpt():
    a = parse_guide(f"<article><h2>Scrap #12</h2><p>{LOREM}</p></article>", "https://www.ign.com/a")
    b = parse_guide(f"<div class='entry-content'><h2>Scrap #12</h2><p>{LOREM}</p></div>",
                    "https://www.powerpyx.com/b")
    g = combine_guides([a, b])
    assert g.sections[0].heading.startswith("[IGN]") and g.sections[1].heading.startswith("[PowerPyx]")
    assert "Scrap #12" in relevant_excerpt(g, "collect scrap 12", max_chars=500)
