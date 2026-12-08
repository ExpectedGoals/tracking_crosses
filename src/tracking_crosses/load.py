"""Reads SkillCorner open-data files into pandas.

The tracking reader is our own rather than kloppy's because kloppy drops each position's is_detected
flag, which says whether the player was seen on screen or extrapolated off it.
"""

import json

import pandas as pd

FRAME_SECONDS = 0.1  # SkillCorner broadcast tracking runs at 10 frames a second


def parse_timestamp(value):
    """
    Converts SkillCorner's "HH:MM:SS.ss" match clock to seconds. The second half starts at 45:00, so
    first-half stoppage time and the start of the second half share values: order frames by frame.
    :param value: String, or None for frames outside play.
    :return: Float seconds, or None.
    """
    if value is None:
        return None
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def load_match(path):
    """
    Reads a match.json file.
    :param path: Path. The {match_id}_match.json file.
    :return: Dictionary. match_id, home_team and away_team ({'id', 'name'}), pitch_length, pitch_width,
             home_team_side (one direction string per period), periods (DataFrame: period, start_frame,
             end_frame) and players (DataFrame: player_id, team_id, name, role, position_group,
             minutes_played, where minutes_played is 0 for an unused substitute).
    """
    with open(path, encoding="utf-8") as f:
        raw = json.load(f)

    players = pd.DataFrame(
        {
            "player_id": [p["id"] for p in raw["players"]],
            "team_id": [p["team_id"] for p in raw["players"]],
            "name": [p["short_name"] for p in raw["players"]],
            "role": [p["player_role"]["acronym"] for p in raw["players"]],
            "position_group": [p["player_role"]["position_group"] for p in raw["players"]],
            "minutes_played": [
                p["playing_time"]["total"]["minutes_played"] if p["playing_time"]["total"] else 0.0
                for p in raw["players"]
            ],
        }
    )
    periods = pd.DataFrame(
        {
            "period": [p["period"] for p in raw["match_periods"]],
            "start_frame": [p["start_frame"] for p in raw["match_periods"]],
            "end_frame": [p["end_frame"] for p in raw["match_periods"]],
        }
    )

    return {
        "match_id": raw["id"],
        "home_team": {"id": raw["home_team"]["id"], "name": raw["home_team"]["short_name"]},
        "away_team": {"id": raw["away_team"]["id"], "name": raw["away_team"]["short_name"]},
        "pitch_length": raw["pitch_length"],
        "pitch_width": raw["pitch_width"],
        "home_team_side": raw["home_team_side"],
        "periods": periods,
        "players": players,
    }


def load_tracking(path):
    """
    Reads a tracking_extrapolated.jsonl file, keeping only frames that belong to a period. Raises
    ValueError if any player position has no is_detected flag.
    :param path: Path. The {match_id}_tracking_extrapolated.jsonl file.
    :return: Tuple. (frames, positions):
             frames: DataFrame, one row per frame: frame, period, time_s, ball_x, ball_y, ball_z,
                     ball_detected, possession_player_id, possession_group, n_players.
             positions: DataFrame, one row per player per frame: frame, period, player_id, x, y,
                        is_detected.
    """
    frame_cols = {
        name: []
        for name in [
            "frame",
            "period",
            "time_s",
            "ball_x",
            "ball_y",
            "ball_z",
            "ball_detected",
            "possession_player_id",
            "possession_group",
            "n_players",
        ]
    }
    position_cols = {name: [] for name in ["frame", "period", "player_id", "x", "y", "is_detected"]}

    with open(path, encoding="utf-8") as f:
        for line in f:
            record = json.loads(line)
            period = record["period"]
            # frames before kick-off, at half-time and after the whistle carry no period
            if period is None:
                continue
            frame = record["frame"]
            ball = record["ball_data"]
            players = record["player_data"]

            frame_cols["frame"].append(frame)
            frame_cols["period"].append(period)
            frame_cols["time_s"].append(parse_timestamp(record["timestamp"]))
            frame_cols["ball_x"].append(ball["x"])
            frame_cols["ball_y"].append(ball["y"])
            frame_cols["ball_z"].append(ball["z"])
            frame_cols["ball_detected"].append(ball["is_detected"])
            frame_cols["possession_player_id"].append(record["possession"]["player_id"])
            frame_cols["possession_group"].append(record["possession"]["group"])
            frame_cols["n_players"].append(len(players))

            for player in players:
                position_cols["frame"].append(frame)
                position_cols["period"].append(period)
                position_cols["player_id"].append(player["player_id"])
                position_cols["x"].append(player["x"])
                position_cols["y"].append(player["y"])
                position_cols["is_detected"].append(player["is_detected"])

    frames = pd.DataFrame(frame_cols)
    # nullable dtypes, because frames with no ball carry None for every ball field
    frames = frames.astype(
        {
            "ball_x": "Float64",
            "ball_y": "Float64",
            "ball_z": "Float64",
            "ball_detected": "boolean",
            "possession_player_id": "Int64",
        }
    )
    positions = pd.DataFrame(position_cols)
    missing = positions["is_detected"].isna()
    if missing.any():
        raise ValueError(
            f"{path}: {missing.sum()} player positions have no is_detected flag, "
            f"the first in frame {positions.loc[missing, 'frame'].iloc[0]}"
        )
    positions = positions.astype({"is_detected": bool})
    return frames, positions


def load_events(path):
    """
    Reads a dynamic_events.csv file.
    :param path: Path. The {match_id}_dynamic_events.csv file.
    :return: DataFrame. One row per dynamic event, every column as published.
    """
    return pd.read_csv(path, low_memory=False)
