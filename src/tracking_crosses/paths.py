"""Where the project keeps raw data, built tables and generated reports."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "skillcorner"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORTS_DIR = ROOT / "reports"


def match_file(match_id, kind):
    """
    Path to one of a match's raw files.
    :param match_id: Integer. A SkillCorner match id.
    :param kind: String. One of 'match.json', 'tracking_extrapolated.jsonl', 'dynamic_events.csv',
    'phases_of_play.csv'.
    :return: Path. data/raw/skillcorner/{match_id}/{match_id}_{kind}.
    """
    return RAW_DIR / str(match_id) / f"{match_id}_{kind}"
