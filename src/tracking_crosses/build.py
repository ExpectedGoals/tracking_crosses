"""Builds the project's tables from all 20 downloaded matches: opportunities.csv (one row per crossing
opportunity), attackers.csv (one row per attacker per frame of each opportunity) and model_examples.csv (one
row per attacker without the ball at the start of each opportunity, for the model).

Run from the project root; the tables are written to data/processed/:
    python -m tracking_crosses.build
"""

import pandas as pd

from tracking_crosses.attackers import track_attackers
from tracking_crosses.download import all_match_ids
from tracking_crosses.features import model_examples
from tracking_crosses.load import load_events, load_match, load_tracking
from tracking_crosses.opportunities import find_opportunities
from tracking_crosses.paths import PROCESSED_DIR, match_file


def main():
    all_opportunities = []
    all_attackers = []
    all_examples = []
    for match_id in all_match_ids():
        match = load_match(match_file(match_id, "match.json"))
        frames, positions = load_tracking(match_file(match_id, "tracking_extrapolated.jsonl"))
        events = load_events(match_file(match_id, "dynamic_events.csv"))

        opportunities = find_opportunities(match, frames, positions, events)
        all_opportunities.append(opportunities)
        all_attackers.append(track_attackers(match, positions, events, opportunities))
        all_examples.append(model_examples(match, positions, opportunities))
        print(f"{match_id}: {len(opportunities)} opportunities")

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tables_by_name = [
        ("opportunities", all_opportunities),
        ("attackers", all_attackers),
        ("model_examples", all_examples),
    ]
    for name, tables in tables_by_name:
        table = pd.concat(tables, ignore_index=True)
        path = PROCESSED_DIR / f"{name}.csv"
        table.to_csv(path, index=False)
        print(f"{path}: {len(table):,} rows")


if __name__ == "__main__":
    main()
