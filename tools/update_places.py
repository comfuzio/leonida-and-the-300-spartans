"""Refresh assets/gta_vi_places.json from the gtadb.org repository (needs no key and no extra package).

    python tools/update_places.py              # download the newest data from GitHub
    python tools/update_places.py --from DIR   # use landmarks.json and place_labels.json in DIR

The data is CC BY 4.0 by gtadb.org and contributors. They ask people to take it from the repository and
not from the live site, so this script only talks to GitHub.
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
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


def convert(landmarks: dict, labels: dict) -> list[list]:
    """[name, area, x, y, kinds, is_area, unsure] per place; unnamed, removed and unplaced ones are left out."""
    out = [[a["name"], "", round(a["point"][0]), round(a["point"][1]), [], 1, 0]
           for a in labels["labels"] if a["kind"] in AREA_KINDS]
    for entry in landmarks.values():
        full, pos, tags = entry[0], entry[1], entry[6] or []
        name, _, area = full.partition(", ")
        if not pos or not name.strip(" ?") or SKIP_TAGS & set(tags):
            continue
        unsure = "?" in name or bool(UNSURE_TAGS & set(tags))
        name = name.replace("?", "").strip()
        out.append([name, area, round(pos[0]), round(pos[1]), list(kinds_of(name, tags)), 0, int(unsure)])
    return sorted(out, key=lambda p: (not p[5], p[0], p[1], p[2], p[3]))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="folder", type=Path, help="folder with the two source files")
    folder = ap.parse_args().folder
    places = convert(read("landmarks.json", folder), read("place_labels.json", folder))
    if len(places) < 1000:
        print(f"Only {len(places)} places: the source format may have changed. Nothing written.")
        return 1
    head = {"credit": CREDIT, "license": "https://creativecommons.org/licenses/by/4.0/",
            "changes": "Shortened by Leonida: only names, areas, rounded positions and kinds of place."}
    body = ",\n".join(json.dumps(p, ensure_ascii=False, separators=(",", ":")) for p in places)
    DATA_FILE.write_text(json.dumps(head, ensure_ascii=False)[:-1] + ', "places": [\n' + body + "\n]}\n",
                         encoding="utf-8", newline="\n")
    print(f"{len(places)} places, {DATA_FILE.stat().st_size / 1000:.0f} kB: {DATA_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
