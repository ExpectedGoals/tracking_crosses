"""Data audit for SkillCorner matches: what the tracking covers, how much of it was seen rather than
extrapolated, and whether the event file agrees with it.

Run from the project root. A match id writes a full report to reports/audit_{match_id}.md; --all writes one
summary of every match to reports/audit_summary.md:
    python -m tracking_crosses.audit 1886347
    python -m tracking_crosses.audit --all
"""

import argparse

import numpy as np
import pandas as pd

from tracking_crosses.download import all_match_ids
from tracking_crosses.load import FRAME_SECONDS, load_events, load_match, load_tracking
from tracking_crosses.paths import REPORTS_DIR, match_file

MAX_PLAUSIBLE_SPEED = 12.0  # m/s
OFF_PITCH_MARGIN = 2.0  # meters beyond the touchline or goal line before a position counts as off the pitch
PLAYERS_ON_PITCH = 22
EVENT_MATCH_DISTANCE = 1.0  # meters between an event's location and the tracked player's before they disagree


def frame_coverage(match, frames):
    """
    Per period, how many frames the match metadata promises against how many carry player positions, and
    whether the clock advances by FRAME_SECONDS from each frame to the next.
    :param match: Dictionary. From load_match.
    :param frames: DataFrame. From load_tracking.
    :return: DataFrame. One row per period; 'with players' is a fraction.
    """
    rows = []
    for period in match["periods"].itertuples():
        in_period = frames[frames["period"] == period.period]
        expected = period.end_frame - period.start_frame + 1
        with_players = int((in_period["n_players"] > 0).sum())
        clock_steps = in_period["time_s"].diff().dropna()
        rows.append(
            {
                "half": period.period,
                "frames expected": expected,
                "frames in file": len(in_period),
                "frames with players": with_players,
                "with players": with_players / expected,
                "minutes without players": (expected - with_players) * FRAME_SECONDS / 60,
                f"clock steps not {FRAME_SECONDS:g} s": int((~np.isclose(clock_steps, FRAME_SECONDS)).sum()),
                "gaps in frame numbers": int((in_period["frame"].diff() > 1).sum()),
            }
        )
    return pd.DataFrame(rows)


def position_groups(players):
    """
    Each player's SkillCorner position group, with goalkeepers named: SkillCorner files them under 'Other'.
    :param players: DataFrame. The 'players' table from load_match.
    :return: Series. Aligned with players.
    """
    return players["position_group"].where(players["role"] != "GK", "Goalkeeper")


def ids_not_in_roster(match, positions):
    """
    Finds tracked players who are missing from the match file.
    :param match: Dictionary. From load_match.
    :param positions: DataFrame. From load_tracking.
    :return: List. Player ids, in order.
    """
    return sorted(set(positions["player_id"]) - set(match["players"]["player_id"]))


def detection_tables(match, positions):
    """
    Share of player positions that were seen on screen rather than extrapolated. Goalkeepers form their own
    position group, and positions of players missing from the roster are labeled 'not in roster'.
    :param match: Dictionary. From load_match.
    :param positions: DataFrame. From load_tracking.
    :return: Dictionary. DataFrames 'by half', 'by team' and 'by position group' (with 'players seen' as a
             fraction) and 'per frame' (the distribution of players tracked and players seen in each frame
             that has any), plus the float 'nobody seen', the fraction of those frames in which every
             position is extrapolated.
    """
    players = match["players"].assign(position_group=position_groups(match["players"]))
    df = positions.merge(players[["player_id", "team_id", "position_group"]], on="player_id", how="left")
    team_names = {
        match["home_team"]["id"]: match["home_team"]["name"],
        match["away_team"]["id"]: match["away_team"]["name"],
    }
    df["team"] = df["team_id"].map(team_names).fillna("not in roster")
    df["position_group"] = df["position_group"].fillna("not in roster")

    def share_seen(grouped):
        return (
            grouped["is_detected"]
            .agg(["mean", "size"])
            .rename(columns={"mean": "players seen", "size": "total player positions"})
            .reset_index()
        )

    per_frame = df.groupby("frame").agg(
        **{"players tracked": ("player_id", "size"), "players seen": ("is_detected", "sum")}
    )
    quantiles = per_frame.quantile([0.1, 0.5, 0.9]).T
    quantiles.columns = ["10th pct", "median", "90th pct"]

    return {
        "by half": share_seen(df.groupby("period")).rename(columns={"period": "half"}),
        "by team": share_seen(df.groupby("team")),
        "by position group": share_seen(df.groupby("position_group")),
        "per frame": quantiles.reset_index(names="players per frame"),
        "nobody seen": (per_frame["players seen"] == 0).mean(),
    }


def ball_coverage(frames):
    """
    How often the ball has a position, and how often that position was seen rather than extrapolated.
    :param frames: DataFrame. From load_tracking.
    :return: DataFrame. One row per period, over frames that carry player positions, with fractions.
    """
    tracked = frames[frames["n_players"] > 0]
    rows = []
    for period, group in tracked.groupby("period"):
        has_ball = group["ball_x"].notna()
        rows.append(
            {
                "half": period,
                "frames": len(group),
                "with ball position": has_ball.mean(),
                "ball seen": group["ball_detected"].fillna(False).astype(bool).mean(),
            }
        )
    return pd.DataFrame(rows)


def coordinate_check(match, positions):
    """
    Position ranges against the pitch. Coordinates are meters from the centre spot, x along the length.
    :param match: Dictionary. From load_match.
    :param positions: DataFrame. From load_tracking.
    :return: DataFrame. One row per axis, counting positions beyond the pitch plus OFF_PITCH_MARGIN.
    """
    half_length = match["pitch_length"] / 2
    half_width = match["pitch_width"] / 2
    rows = []
    for axis, half in [("x", half_length), ("y", half_width)]:
        values = positions[axis]
        rows.append(
            {
                "axis": axis,
                "pitch half-size (m)": half,
                "min": values.min(),
                "max": values.max(),
                "total positions": len(values),
                f"beyond pitch + {OFF_PITCH_MARGIN:g} m": int((values.abs() > half + OFF_PITCH_MARGIN).sum()),
            }
        )
    return pd.DataFrame(rows)


def stated_attack(match, team_id, period):
    """
    Which way the match file says a team attacks in a period.
    :param match: Dictionary. From load_match.
    :param team_id: Integer.
    :param period: Integer. 1 or 2.
    :return: String. 'left_to_right' or 'right_to_left'.
    """
    home_side = match["home_team_side"][period - 1]
    if team_id == match["home_team"]["id"]:
        return home_side
    return "left_to_right" if home_side == "right_to_left" else "right_to_left"


def direction_of_play(match, positions):
    """
    Infers which way each team attacks in each period from where its goalkeeper stands, and compares that
    with the match file's home_team_side. A team whose keeper stands at positive x defends the goal at
    positive x, so it attacks right to left.
    :param match: Dictionary. From load_match.
    :param positions: DataFrame. From load_tracking.
    :return: DataFrame. One row per period and team.
    """
    players = match["players"]
    keepers = players.loc[players["role"] == "GK", ["player_id", "team_id"]]
    df = positions.merge(keepers, on="player_id")
    home_id = match["home_team"]["id"]

    rows = []
    for (period, team_id), group in df.groupby(["period", "team_id"]):
        median_x = group["x"].median()
        inferred = "right_to_left" if median_x > 0 else "left_to_right"
        stated = stated_attack(match, team_id, period)
        rows.append(
            {
                "half": period,
                "team": match["home_team"]["name"] if team_id == home_id else match["away_team"]["name"],
                "keeper median x": median_x,
                "inferred attack": inferred,
                "match file says": stated,
                "agree": inferred == stated,
            }
        )
    return pd.DataFrame(rows)


def event_conflicts(match, events):
    """
    Counts player possessions whose team details contradict the match file.
    :param match: Dictionary. From load_match.
    :param events: DataFrame. From load_events.
    :return: DataFrame. One row: the number of player possessions, how many have the team attacking the other
             way from the match file, and how many name a player who is not in that team's roster.
    """
    possessions = events[events["event_type"] == "player_possession"]
    stated = [
        stated_attack(match, team_id, period)
        for team_id, period in zip(possessions["team_id"], possessions["period"])
    ]
    roster_team = possessions["player_id"].map(match["players"].set_index("player_id")["team_id"])
    return pd.DataFrame(
        [
            {
                "player possessions": len(possessions),
                "direction conflicts": int((possessions["attacking_side"] != stated).sum()),
                "roster conflicts": int((possessions["team_id"] != roster_team).sum()),
            }
        ]
    )


def event_locations(positions, events):
    """
    How closely the event file's location for the player on the ball matches the tracking, at the first and
    last touch of each possession. A player with no tracked position at that frame counts as not seen.
    :param positions: DataFrame. From load_tracking.
    :param events: DataFrame. From load_events.
    :return: DataFrame. One row per touch; the distance columns cover seen players only.
    """
    possessions = events[events["event_type"] == "player_possession"]
    rows = []
    for touch, suffix in [("first", "start"), ("last", "end")]:
        located = possessions.merge(
            positions[["frame", "player_id", "x", "y", "is_detected"]],
            left_on=[f"frame_{suffix}", "player_id"],
            right_on=["frame", "player_id"],
            how="left",
        )
        # event coordinates are rotated so that the event's team always attacks left to right
        sign = np.where(located["attacking_side"] == "left_to_right", 1, -1)
        distance = np.hypot(
            located["x"] * sign - located[f"x_{suffix}"], located["y"] * sign - located[f"y_{suffix}"]
        )
        seen = located["is_detected"].eq(True)
        rows.append(
            {
                "touch": touch,
                "possessions": len(located),
                "tracked": located["x"].notna().mean(),
                "seen": seen.mean(),
                "median distance (m)": distance[seen].median(),
                f"within {EVENT_MATCH_DISTANCE:g} m": (distance[seen] <= EVENT_MATCH_DISTANCE).mean(),
            }
        )
    return pd.DataFrame(rows)


def frame_to_frame_speeds(positions):
    """
    Each player's speed between consecutive frames, without smoothing. A pair counts only if the frames are
    adjacent and in the same period, so a gap in the tracking never produces a speed.
    :param positions: DataFrame. From load_tracking.
    :return: DataFrame: player_id, frame, period, speed (m/s), pair ('both seen', 'both estimated' or
             'seen/estimated switch').
    """
    df = positions.sort_values(["player_id", "frame"]).reset_index(drop=True)
    grouped = df.groupby("player_id")
    prev_frame = grouped["frame"].shift(1)
    prev_period = grouped["period"].shift(1)
    prev_x = grouped["x"].shift(1)
    prev_y = grouped["y"].shift(1)
    prev_detected = grouped["is_detected"].shift(1)

    adjacent = (df["frame"] - prev_frame == 1) & (df["period"] == prev_period)
    out = df.loc[adjacent, ["player_id", "frame", "period"]].copy()
    out["speed"] = (
        np.hypot(df.loc[adjacent, "x"] - prev_x[adjacent], df.loc[adjacent, "y"] - prev_y[adjacent])
        / FRAME_SECONDS
    )

    seen_now = df.loc[adjacent, "is_detected"].to_numpy(dtype=bool)
    seen_before = prev_detected[adjacent].to_numpy(dtype=bool)
    out["pair"] = np.select(
        [seen_now & seen_before, ~seen_now & ~seen_before],
        ["both seen", "both estimated"],
        default="seen/estimated switch",
    )
    return out


def speed_summary(speeds):
    """
    Distribution of raw frame-to-frame speeds by whether the two positions were seen or estimated.
    :param speeds: DataFrame. From frame_to_frame_speeds.
    :return: DataFrame. One row per kind of frame pair.
    """
    rows = []
    for pair in ["both seen", "both estimated", "seen/estimated switch"]:
        values = speeds.loc[speeds["pair"] == pair, "speed"]
        rows.append(
            {
                "frame pair": pair,
                "pairs": len(values),
                "median m/s": values.median(),
                "99th pct m/s": values.quantile(0.99),
                "max m/s": values.max(),
                f"pairs over {MAX_PLAUSIBLE_SPEED:g} m/s": int((values > MAX_PLAUSIBLE_SPEED).sum()),
            }
        )
    return pd.DataFrame(rows)


def format_value(value):
    """
    Formats a table cell: whole numbers with separators, other numbers to three significant figures.
    :param value: Any. The cell value.
    :return: String.
    """
    if value is None or (isinstance(value, float) and np.isnan(value)) or value is pd.NA:
        return "–"
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, np.integer)):
        return f"{value:,}"
    if isinstance(value, (float, np.floating)):
        if float(value).is_integer() and abs(value) >= 100:
            return f"{int(value):,}"
        return f"{value:,.3g}" if abs(value) < 1000 else f"{value:,.0f}"
    return str(value)


def format_percent(value):
    """
    Formats a fraction as a percentage to one decimal: 0.834 becomes 83.4%.
    :param value: Float, or a missing value.
    :return: String.
    """
    if pd.isna(value):
        return "–"
    return f"{value:.1%}"


def markdown_table(df, percent_columns=()):
    """
    Renders a DataFrame as a GitHub markdown table.
    :param df: DataFrame.
    :param percent_columns: Iterable of strings. Columns holding fractions, shown as percentages.
    :return: String.
    """
    lines = [
        "| " + " | ".join(str(c) for c in df.columns) + " |",
        "|" + "|".join("---" for _ in df.columns) + "|",
    ]
    for row in df.itertuples(index=False):
        cells = [
            format_percent(v) if column in percent_columns else format_value(v)
            for column, v in zip(df.columns, row)
        ]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def load_audit_data(match_id):
    """
    Loads the files the audit reads.
    :param match_id: Integer. A downloaded SkillCorner match id.
    :return: Tuple. (match, frames, positions, events), from the functions in load.
    """
    match = load_match(match_file(match_id, "match.json"))
    frames, positions = load_tracking(match_file(match_id, "tracking_extrapolated.jsonl"))
    events = load_events(match_file(match_id, "dynamic_events.csv"))
    return match, frames, positions, events


def build_report(match_id):
    """
    Runs every check on one match.
    :param match_id: Integer. A downloaded SkillCorner match id.
    :return: String. The report as markdown.
    """
    match, frames, positions, events = load_audit_data(match_id)

    unknown_ids = ids_not_in_roster(match, positions)
    detection = detection_tables(match, positions)

    title = f"{match['home_team']['name']} v {match['away_team']['name']}"
    parts = [
        f"# Data audit: match {match_id}, {title}",
        (
            f"Pitch {match['pitch_length']} x {match['pitch_width']} m. Generated by "
            f"`python -m tracking_crosses.audit {match_id}`."
        ),
        "## Frame coverage",
        markdown_table(frame_coverage(match, frames), percent_columns=["with players"]),
        "## Roster",
        f"Tracked player ids missing from the roster: {unknown_ids if unknown_ids else 'none'}.",
        "## Seen versus extrapolated positions",
        "### By half",
        markdown_table(detection["by half"], percent_columns=["players seen"]),
        "### By team",
        markdown_table(detection["by team"], percent_columns=["players seen"]),
        "### By position group",
        markdown_table(detection["by position group"], percent_columns=["players seen"]),
        "### Players per frame (frames with any tracking)",
        markdown_table(detection["per frame"]),
        (
            f"In {format_percent(detection['nobody seen'])} of these frames no player is seen: every "
            "position is extrapolated."
        ),
        "## Ball",
        markdown_table(ball_coverage(frames), percent_columns=["with ball position", "ball seen"]),
        "## Coordinates",
        markdown_table(coordinate_check(match, positions)),
        "## Direction of play",
        "Keeper median x is indicative of direction of play",
        markdown_table(direction_of_play(match, positions)),
        "## Event data against the tracking data",
        (
            "Each possession in the event file is checked against the match file to make sure the attacking "
            "direction matches and the player is on the attacking team."
        ),
        markdown_table(event_conflicts(match, events)),
        (
            "For the first and last touch of each possession, is the player in the tracking data at that "
            "frame and seen by the camera? How far apart do the event data and tracking data place him?"
        ),
        markdown_table(
            event_locations(positions, events),
            percent_columns=["tracked", "seen", f"within {EVENT_MATCH_DISTANCE:g} m"],
        ),
        "## Raw frame-to-frame speeds",
        (
            "Speeds between consecutive frames, without smoothing, grouped by whether the player was on "
            "camera in both frames. Anything over 12 m/s is almost certainly an error."
        ),
        markdown_table(speed_summary(frame_to_frame_speeds(positions))),
    ]
    return "\n\n".join(parts) + "\n"


def quality_row(match, frames, positions, events):
    """
    One match's line in the summary's data-quality table.
    :param match: Dictionary. From load_match.
    :param frames: DataFrame. From load_tracking.
    :param positions: DataFrame. From load_tracking.
    :param events: DataFrame. From load_events.
    :return: Dictionary. Every measure is a fraction.
    """
    coverage = frame_coverage(match, frames)
    tracked = frames[frames["n_players"] > 0]
    first_touch = event_locations(positions, events).iloc[0]
    return {
        "match": f"{match['home_team']['name']} v {match['away_team']['name']}",
        # a string, so the table doesn't put a thousands separator in it
        "match id": str(match["match_id"]),
        "time tracked": coverage["frames with players"].sum() / coverage["frames expected"].sum(),
        "positions seen": positions["is_detected"].mean(),
        "nobody seen": detection_tables(match, positions)["nobody seen"],
        "ball seen": tracked["ball_detected"].fillna(False).astype(bool).mean(),
        "player on ball seen": first_touch["seen"],
    }


def consistency_row(match, frames, positions, events):
    """
    One match's line in the summary's consistency table.
    :param match: Dictionary. From load_match.
    :param frames: DataFrame. From load_tracking.
    :param positions: DataFrame. From load_tracking.
    :param events: DataFrame. From load_events.
    :return: Dictionary. Counts, except the direction of play (a boolean) and the event locations (fractions).
    """
    coverage = frame_coverage(match, frames)
    conflicts = event_conflicts(match, events).iloc[0]
    within = event_locations(positions, events)[f"within {EVENT_MATCH_DISTANCE:g} m"]
    wrong_count = (frames["n_players"] > 0) & (frames["n_players"] != PLAYERS_ON_PITCH)
    return {
        "match id": str(match["match_id"]),
        "frames missing": int((coverage["frames expected"] - coverage["frames in file"]).sum()),
        f"tracked frames without {PLAYERS_ON_PITCH} players": int(wrong_count.sum()),
        "ids not in roster": len(ids_not_in_roster(match, positions)),
        "keepers confirm direction": bool(direction_of_play(match, positions)["agree"].all()),
        "event direction conflicts": int(conflicts["direction conflicts"]),
        "event roster conflicts": int(conflicts["roster conflicts"]),
        f"first touch within {EVENT_MATCH_DISTANCE:g} m": within.iloc[0],
        f"last touch within {EVENT_MATCH_DISTANCE:g} m": within.iloc[1],
    }


def build_summary(match_ids):
    """
    Runs the main checks on several matches and puts them on one page.
    :param match_ids: List. Downloaded SkillCorner match ids.
    :return: String. The summary as markdown.
    """
    quality_rows = []
    consistency_rows = []
    for match_id in match_ids:
        match, frames, positions, events = load_audit_data(match_id)
        quality_rows.append(quality_row(match, frames, positions, events))
        consistency_rows.append(consistency_row(match, frames, positions, events))

    quality = pd.DataFrame(quality_rows)
    consistency = pd.DataFrame(consistency_rows)
    measures = [column for column in quality.columns if column not in ("match", "match id")]
    spread = quality[measures].agg(["min", "median", "max"]).T.reset_index(names="measure")
    within_columns = [column for column in consistency.columns if "within" in column]

    parts = [
        f"# Data audit: summary of {len(match_ids)} matches",
        "Generated by `python -m tracking_crosses.audit --all`.",
        "## Data quality",
        (
            "'Time tracked' is the share of match time with player positions. 'Positions seen' is the "
            "share of those positions seen on camera rather than extrapolated, and 'nobody seen' the share "
            "of tracked frames in which every position is extrapolated. 'Player on ball seen' is measured at "
            "the first touch of each possession."
        ),
        markdown_table(spread, percent_columns=["min", "median", "max"]),
        markdown_table(quality, percent_columns=measures),
        "## Consistency",
        (
            "Do the tracking, event and match files agree? 'Keepers confirm direction' compares where the "
            "goalkeepers stand with the match file's direction of play. The touch columns cover players seen "
            "on camera: the share whose event location is within "
            f"{EVENT_MATCH_DISTANCE:g} m of their tracked position."
        ),
        markdown_table(consistency, percent_columns=within_columns),
    ]
    return "\n\n".join(parts) + "\n"


def main():
    parser = argparse.ArgumentParser(description="Audit downloaded SkillCorner matches.")
    parser.add_argument("match_ids", nargs="*", type=int, help="match ids to audit in full")
    parser.add_argument("--all", action="store_true", help="summarize every match in matches.json")
    args = parser.parse_args()
    if not args.match_ids and not args.all:
        parser.error("give one or more match ids, or --all")

    REPORTS_DIR.mkdir(exist_ok=True)
    if args.all:
        path = REPORTS_DIR / "audit_summary.md"
        path.write_text(build_summary(all_match_ids()), encoding="utf-8")
        print(f"all: {path}")
    for match_id in args.match_ids:
        path = REPORTS_DIR / f"audit_{match_id}.md"
        path.write_text(build_report(match_id), encoding="utf-8")
        print(f"{match_id}: {path}")


if __name__ == "__main__":
    main()
