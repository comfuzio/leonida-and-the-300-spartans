"""Refresh assets/gta_vi_places.json from the gtadb.org repository (needs no key and no extra package).

    python tools/update_places.py              # download the newest data from GitHub
    python tools/update_places.py --from DIR   # use landmarks.json and place_labels.json in DIR

The data is CC BY 4.0 by gtadb.org and contributors. They ask people to take it from the repository and
not from the live site, so this script only talks to GitHub. A weekly GitHub job
(.github/workflows/update-places.yml) runs it and opens a pull request when something changed.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from places import CREDIT, DATA_FILE, kinds_of  # noqa: E402

RAW = "https://raw.githubusercontent.com/rolux/gtadb.org/main/"
FILES = {"landmarks.json": "map/data/6/landmarks.json", "place_labels.json": "leonida/data/place_labels.json"}
SKIP_TAGS = {"demolished", "fictional", "//not-on-the-map", "//doesnt_exist", "//doesnt-exist?", "gtav"}
UNSURE_TAGS = {"unconfirmed", "uncomfirmed", "//may-not-exist", "//todo_not_here?"}
AREA_KINDS = {"county", "municipality", "district", "neighborhood", "locality", "area", "property", "natural",
              "major natural"}


def read(name: str, folder: Path | None) -> dict:
    if folder is not None:
        return json.loads((folder / name).read_text(encoding="utf-8-sig"))
    with urllib.request.urlopen(RAW + FILES[name], timeout=60) as r:  # noqa: S310 - fixed https address
        return json.loads(r.read().decode("utf-8-sig"))


def unfinished(name: str) -> bool:
    """True for a stand-in the volunteers use until a building has a name: "_ Mamey Cir", "? (N)", "C"."""
    name = re.sub(r"\([^)]*\)", "", name.replace("?", "")).strip()
    return len(name) < 2 or name.startswith("_")


def convert(landmarks: dict, labels: dict) -> list[list]:
    """[name, area, x, y, kinds, is_area, unsure] per place; unnamed, removed and unplaced ones are left out."""
    out = [[a["name"], "", round(a["point"][0]), round(a["point"][1]), [], 1, 0]
           for a in labels["labels"] if a["kind"] in AREA_KINDS]
    for entry in landmarks.values():
        full, pos, tags = entry[0], entry[1], entry[6] or []
        name, _, area = full.partition(", ")
        if not pos or unfinished(name) or SKIP_TAGS & set(tags):
            continue
        unsure = "?" in name or bool(UNSURE_TAGS & set(tags))
        name = name.replace("?", "").strip()
        out.append([name, area, round(pos[0]), round(pos[1]), list(kinds_of(name, tags)), 0, int(unsure)])
    return sorted(out, key=lambda p: (not p[5], p[0], p[1], p[2], p[3]))


def problem(new: list[list], old: list[list]) -> str:
    """Why the new list must not replace the old one, or "" when it looks fine."""
    if len(new) < 1000:
        return f"only {len(new)} places"
    if len(new) < 0.9 * len(old):
        return f"{len(new)} places instead of {len(old)}"
    return ""


def report(new: list[list], old: list[list], limit: int = 60) -> str:
    """What changed, as Markdown for the pull request."""
    def label(p: list) -> str:
        return " ".join((f"{p[0]}, {p[1]}" if p[1] else p[0]).replace("`", "'").split())
    a, b = Counter(map(label, old)), Counter(map(label, new))
    added, removed = sorted((b - a).elements()), sorted((a - b).elements())
    out = [f"New place data from [gtadb.org](https://github.com/rolux/gtadb.org) (CC BY 4.0): {len(old)} places "
           f"before, {len(new)} now. {len(added)} names added, {len(removed)} removed; positions or kinds of "
           "others may have changed too.", "",
           "The names are written by volunteers and end up in what the AI reads: have a quick look before merging."]
    for title, names in (("Added", added), ("Removed", removed)):
        if names:
            more = [f"... and {len(names) - limit} more"] if len(names) > limit else []
            out += ["", f"**{title}**", "", "```text", *names[:limit], *more, "```"]
    return "\n".join(out) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="folder", type=Path, help="folder with the two source files")
    ap.add_argument("--report", type=Path, help="write what changed to this Markdown file")
    args = ap.parse_args()
    folder = args.folder
    old = json.loads(DATA_FILE.read_text(encoding="utf-8"))["places"] if DATA_FILE.exists() else []
    places = convert(read("landmarks.json", folder), read("place_labels.json", folder))
    if why := problem(places, old):
        print(f"Nothing written: {why}. The source format may have changed.")
        return 1
    if args.report:
        args.report.write_text(report(places, old), encoding="utf-8")
    head = {"credit": CREDIT, "license": "https://creativecommons.org/licenses/by/4.0/",
            "changes": "Shortened by Leonida: only names, areas, rounded positions and kinds of place."}
    body = ",\n".join(json.dumps(p, ensure_ascii=False, separators=(",", ":")) for p in places)
    DATA_FILE.write_text(json.dumps(head, ensure_ascii=False)[:-1] + ', "places": [\n' + body + "\n]}\n",
                         encoding="utf-8", newline="\n")
    print(f"{len(places)} places, {DATA_FILE.stat().st_size / 1000:.0f} kB: {DATA_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
