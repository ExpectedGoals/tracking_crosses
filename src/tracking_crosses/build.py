"""Builds the project's two tables from all 20 downloaded matches: opportunities.csv (one row per crossing
opportunity) and attackers.csv (one row per attacker per frame of each opportunity).

Run from the project root; the tables are written to data/processed/:
    python -m tracking_crosses.build
"""

import pandas as pd

from tracking_crosses.attackers import track_attackers
from tracking_crosses.download import all_match_ids
from tracking_crosses.load import load_events, load_match, load_tracking
from tracking_crosses.opportunities import find_opportunities
from tracking_crosses.paths import PROCESSED_DIR, match_file


def main():
    all_opportunities = []
    all_attackers = []
    for match_id in all_match_ids():
        match = load_match(match_file(match_id, "match.json"))
        frames, positions = load_tracking(match_file(match_id, "tracking_extrapolated.jsonl"))
        events = load_events(match_file(match_id, "dynamic_events.csv"))

        opportunities = find_opportunities(match, frames, positions, events)
        all_opportunities.append(opportunities)
        all_attackers.append(track_attackers(match, positions, events, opportunities))
        print(f"{match_id}: {len(opportunities)} opportunities")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    for name, tables in [("opportunities", all_opportunities), ("attackers", all_attackers)]:
        table = pd.concat(tables, ignore_index=True)
        path = PROCESSED_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"{path}: {len(table):,} rows")


if __name__ == "__main__":
    main()
