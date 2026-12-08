import json

import pandas as pd
import pytest

from tracking_crosses.load import load_match, load_tracking, parse_timestamp


def write_jsonl(path, records):
    path.write_text("\n".join(json.dumps(r) for r in records) + "\n", encoding="utf-8")


def frame_record(frame, period, timestamp, players, ball=None):
    ball = ball or {"x": None, "y": None, "z": None, "is_detected": None}
    return {
        "frame": frame,
        "timestamp": timestamp,
        "period": period,
        "ball_data": ball,
        "possession": {"player_id": None, "group": None},
        "image_corners_projection": {},
        "player_data": players,
    }


def test_parse_timestamp():
    assert parse_timestamp("01:02:03.40") == pytest.approx(3723.4)
    assert parse_timestamp("00:00:00.10") == pytest.approx(0.1)
    assert parse_timestamp(None) is None


def test_load_tracking_skips_frames_outside_periods_and_keeps_detection(tmp_path):
    path = tmp_path / "tracking.jsonl"
    write_jsonl(
        path,
        [
            frame_record(0, None, None, []),
            frame_record(
                10,
                1,
                "00:00:00.00",
                [
                    {"x": 1.0, "y": 2.0, "player_id": 7, "is_detected": True},
                    {"x": -3.0, "y": 4.0, "player_id": 8, "is_detected": False},
                ],
                ball={"x": 0.5, "y": 0.5, "z": 0.1, "is_detected": True},
            ),
            frame_record(11, 1, "00:00:00.10", []),
        ],
    )

    frames, positions = load_tracking(path)

    assert frames["frame"].tolist() == [10, 11]
    assert frames["n_players"].tolist() == [2, 0]
    assert frames["time_s"].tolist() == pytest.approx([0.0, 0.1])
    assert bool(frames["ball_detected"].iloc[0]) is True
    assert pd.isna(frames["ball_x"].iloc[1])
    assert positions["player_id"].tolist() == [7, 8]
    assert positions["is_detected"].tolist() == [True, False]
    assert positions["is_detected"].dtype == bool


def test_load_tracking_rejects_a_missing_detection_flag(tmp_path):
    path = tmp_path / "tracking.jsonl"
    write_jsonl(
        path,
        [
            frame_record(
                10,
                1,
                "00:00:00.00",
                [
                    {"x": 1.0, "y": 2.0, "player_id": 7, "is_detected": True},
                    {"x": -3.0, "y": 4.0, "player_id": 8, "is_detected": None},
                ],
            ),
        ],
    )

    with pytest.raises(
        ValueError, match="1 player positions have no is_detected flag, the first in frame 10"
    ):
        load_tracking(path)


def player_record(player_id, team_id, name, role, position_group, total):
    return {
        "id": player_id,
        "team_player_id": player_id + 1000,  # SkillCorner's per-club id, which the tracking doesn't use
        "team_id": team_id,
        "short_name": name,
        "player_role": {"acronym": role, "position_group": position_group},
        "playing_time": {"total": total},
    }


def test_load_match(tmp_path):
    path = tmp_path / "match.json"
    record = {
        "id": 99,
        "home_team": {"id": 1, "name": "Home Football Club", "short_name": "Home"},
        "away_team": {"id": 2, "name": "Away Football Club", "short_name": "Away"},
        "pitch_length": 104,
        "pitch_width": 68,
        "home_team_side": ["right_to_left", "left_to_right"],
        "match_periods": [
            {"period": 1, "start_frame": 10, "end_frame": 100},
            {"period": 2, "start_frame": 110, "end_frame": 220},
        ],
        "players": [
            player_record(7, 1, "A. Keeper", "GK", "Other", {"minutes_played": 98.4}),
            player_record(8, 2, "B. Bench", "SUB", "Other", None),  # an unused substitute has no total
        ],
    }
    path.write_text(json.dumps(record), encoding="utf-8")

    match = load_match(path)

    assert match["match_id"] == 99
    assert match["home_team"] == {"id": 1, "name": "Home"}
    assert match["away_team"] == {"id": 2, "name": "Away"}
    assert (match["pitch_length"], match["pitch_width"]) == (104, 68)
    assert match["home_team_side"] == ["right_to_left", "left_to_right"]
    assert match["periods"].to_dict("list") == {
        "period": [1, 2],
        "start_frame": [10, 110],
        "end_frame": [100, 220],
    }
    assert match["players"].to_dict("list") == {
        "player_id": [7, 8],
        "team_id": [1, 2],
        "name": ["A. Keeper", "B. Bench"],
        "role": ["GK", "SUB"],
        "position_group": ["Other", "Other"],
        "minutes_played": [98.4, 0.0],
    }
