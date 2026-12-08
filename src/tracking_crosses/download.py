"""Downloads SkillCorner open-data matches into data/raw/skillcorner/{match_id}/.

Run from the project root:
    python -m tracking_crosses.download 1886347
    python -m tracking_crosses.download --all
"""

import argparse
import json
import urllib.request

from tracking_crosses.paths import RAW_DIR, match_file

RAW_URL = "https://raw.githubusercontent.com/SkillCorner/opendata/master/data"
# tracking files live in Git LFS, where the raw URL serves a pointer instead of the data
LFS_URL = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data"


def fetch(url, dest):
    """
    Downloads one file unless a non-empty copy is already on disk. Writes to a .part file first so an
    interrupted download never looks complete.
    :param url: String. The file's URL.
    :param dest: Path. Where to save it.
    :return: Path. The saved file.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    urllib.request.urlretrieve(url, part)
    part.replace(dest)
    return dest


def download_match(match_id):
    """
    Downloads a match's four files and checks the tracking file holds JSON lines, not an LFS pointer.
    :param match_id: Integer. A SkillCorner match id from matches.json.
    :return: Path. The match's folder.
    """
    remote = f"matches/{match_id}/{match_id}"
    fetch(f"{RAW_URL}/{remote}_match.json", match_file(match_id, "match.json"))
    fetch(f"{RAW_URL}/{remote}_dynamic_events.csv", match_file(match_id, "dynamic_events.csv"))
    fetch(f"{RAW_URL}/{remote}_phases_of_play.csv", match_file(match_id, "phases_of_play.csv"))
    tracking = fetch(
        f"{LFS_URL}/{remote}_tracking_extrapolated.jsonl", match_file(match_id, "tracking_extrapolated.jsonl")
    )

    with open(tracking, encoding="utf-8") as f:
        first_char = f.read(1)
    if first_char != "{":
        raise ValueError(f"{tracking} does not start with JSON; it is probably an LFS pointer")
    return tracking.parent


def all_match_ids():
    """
    Reads every match id from the repo's matches.json, downloading that file if needed.
    :return: List. Integer match ids.
    """
    path = fetch(f"{RAW_URL}/matches.json", RAW_DIR / "matches.json")
    with open(path, encoding="utf-8") as f:
        return [match["id"] for match in json.load(f)]


def main():
    parser = argparse.ArgumentParser(description="Download SkillCorner open-data matches.")
    parser.add_argument("match_ids", nargs="*", type=int, help="match ids to download")
    parser.add_argument("--all", action="store_true", help="download every match in matches.json")
    args = parser.parse_args()

    match_ids = all_match_ids() if args.all else args.match_ids
    if not match_ids:
        parser.error("give one or more match ids, or --all")
    for match_id in match_ids:
        print(f"{match_id}: {download_match(match_id)}")


if __name__ == "__main__":
    main()
