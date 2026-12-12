import pandas as pd
import pytest

from tracking_crosses.audit import (
    consistency_row,
    detection_tables,
    direction_of_play,
    event_conflicts,
    event_locations,
    frame_coverage,
    frame_to_frame_speeds,
    markdown_table,
    quality_row,
)


def positions_frame(rows):
    return pd.DataFrame(rows, columns=["frame", "period", "player_id", "x", "y", "is_detected"])


def two_team_match():
    return {
        "match_id": 99,
        "home_team": {"id": 1, "name": "Home"},
        "away_team": {"id": 2, "name": "Away"},
        "home_team_side": ["right_to_left", "left_to_right"],
        "periods": pd.DataFrame({"period": [1], "start_frame": [1], "end_frame": [4]}),
        "players": pd.DataFrame(
            {
                "player_id": [10, 20],
                "team_id": [1, 2],
                "role": ["GK", "GK"],
                "position_group": ["Other", "Other"],
            }
        ),
    }


def possession(team_id, player_id, side, frames, start, end, period=1, event_type="player_possession"):
    return {
        "event_type": event_type,
        "period": period,
        "team_id": team_id,
        "player_id": player_id,
        "attacking_side": side,
        "frame_start": frames[0],
        "frame_end": frames[1],
        "x_start": start[0],
        "y_start": start[1],
        "x_end": end[0],
        "y_end": end[1],
    }


def test_speeds_skip_gaps_and_period_changes():
    positions = positions_frame(
        [
            (1, 1, 7, 0.0, 0.0, True),
            (2, 1, 7, 0.5, 0.0, True),  # adjacent: 0.5 m in 0.1 s is 5 m/s
            (4, 1, 7, 9.0, 0.0, True),  # gap after frame 2: no speed
            (5, 2, 7, 0.0, 0.0, True),  # adjacent frame number but a new period: no speed
        ]
    )

    speeds = frame_to_frame_speeds(positions)

    assert speeds["frame"].tolist() == [2]
    assert speeds["speed"].iloc[0] == pytest.approx(5.0)
    assert speeds["pair"].iloc[0] == "both seen"


def test_speed_pairs_are_labeled_by_detection():
    positions = positions_frame(
        [
            (1, 1, 7, 0.0, 0.0, True),
            (2, 1, 7, 0.1, 0.0, False),
            (3, 1, 7, 0.2, 0.0, False),
        ]
    )

    speeds = frame_to_frame_speeds(positions)

    assert speeds["pair"].tolist() == ["seen/estimated switch", "both estimated"]


def test_direction_of_play_reads_keeper_side():
    match = {
        "home_team": {"id": 1, "name": "Home"},
        "away_team": {"id": 2, "name": "Away"},
        "home_team_side": ["right_to_left", "left_to_right"],
        "players": pd.DataFrame({"player_id": [10, 20], "team_id": [1, 2], "role": ["GK", "GK"]}),
    }
    # home keeper at positive x in period 1 defends that goal, so home attacks right to left
    positions = positions_frame(
        [
            (1, 1, 10, 48.0, 0.0, True),
            (1, 1, 20, -47.0, 0.0, True),
            (9, 2, 10, -49.0, 0.0, True),
            (9, 2, 20, 46.0, 0.0, False),
        ]
    )

    result = direction_of_play(match, positions)

    assert result["agree"].all()
    home_period_1 = result[(result["half"] == 1) & (result["team"] == "Home")].iloc[0]
    assert home_period_1["inferred attack"] == "right_to_left"


def test_frame_coverage_counts_clock_steps_off_the_frame_rate():
    match = {"periods": pd.DataFrame({"period": [1], "start_frame": [10], "end_frame": [13]})}
    frames = pd.DataFrame(
        {
            "frame": [10, 11, 12, 13],
            "period": [1, 1, 1, 1],
            "time_s": [0.0, 0.1, 0.2, 0.5],
            "n_players": [22, 22, 0, 22],
        }
    )

    coverage = frame_coverage(match, frames).iloc[0]

    assert coverage["clock steps not 0.1 s"] == 1
    assert coverage["frames with players"] == 3
    assert coverage["with players"] == pytest.approx(0.75)


def test_detection_tables_name_keepers_and_flag_players_missing_from_the_roster():
    match = {
        "home_team": {"id": 1, "name": "Home"},
        "away_team": {"id": 2, "name": "Away"},
        "players": pd.DataFrame(
            {
                "player_id": [10, 11],
                "team_id": [1, 2],
                "position_group": ["Other", "Midfield"],
                "role": ["GK", "CM"],
            }
        ),
    }
    positions = positions_frame(
        [
            (1, 1, 10, 48.0, 0.0, False),
            (1, 1, 11, 0.0, 0.0, True),
            (1, 1, 99, 5.0, 0.0, True),  # player 99 is not in the roster
        ]
    )

    tables = detection_tables(match, positions)

    assert tables["by team"]["team"].tolist() == ["Away", "Home", "not in roster"]
    assert tables["by position group"]["position_group"].tolist() == [
        "Goalkeeper",
        "Midfield",
        "not in roster",
    ]


def test_markdown_table_shows_percent_columns_as_percentages():
    table = pd.DataFrame({"share": [0.834], "ratio": [0.834]})

    assert markdown_table(table, percent_columns=["share"]).splitlines()[-1] == "| 83.4% | 0.834 |"


def test_event_conflicts_count_wrong_directions_and_wrong_teams():
    events = pd.DataFrame(
        [
            possession(1, 10, "right_to_left", (1, 2), (0, 0), (0, 0)),
            possession(2, 20, "left_to_right", (1, 2), (0, 0), (0, 0)),
            possession(1, 10, "left_to_right", (1, 2), (0, 0), (0, 0), period=2),
            possession(2, 20, "right_to_left", (1, 2), (0, 0), (0, 0)),  # wrong direction
            possession(1, 20, "right_to_left", (1, 2), (0, 0), (0, 0)),  # player 20 is on team 2
            possession(1, 98, "right_to_left", (1, 2), (0, 0), (0, 0)),  # player 98 is on neither
            possession(1, 20, "left_to_right", (1, 2), (0, 0), (0, 0), event_type="off_ball_run"),
        ]
    )

    conflicts = event_conflicts(two_team_match(), events).iloc[0]

    assert conflicts["player possessions"] == 6
    assert conflicts["direction conflicts"] == 1
    assert conflicts["roster conflicts"] == 2


def test_event_locations_turn_the_tracking_to_the_attacking_direction():
    positions = positions_frame(
        [
            (1, 1, 10, 30.0, 10.0, True),
            (2, 1, 10, 33.0, 14.0, True),
            (1, 1, 20, -20.0, 5.0, True),
            (2, 1, 20, -20.0, 5.0, False),  # not seen, so its distance doesn't count
        ]
    )
    events = pd.DataFrame(
        [
            # attacks right to left, so the event coordinates are negated; the last touch is 5 m out
            possession(1, 10, "right_to_left", (1, 2), (-30.0, -10.0), (-30.0, -10.0)),
            possession(2, 20, "left_to_right", (1, 2), (-20.0, 5.0), (0.0, 0.0)),
            possession(2, 20, "left_to_right", (3, 3), (0.0, 0.0), (0.0, 0.0)),  # no tracking at frame 3
        ]
    )

    first, last = event_locations(positions, events).to_dict("records")

    assert first["possessions"] == 3
    assert first["tracked"] == pytest.approx(2 / 3)
    assert first["seen"] == pytest.approx(2 / 3)
    assert first["within 1 m"] == 1
    assert last["tracked"] == pytest.approx(2 / 3)
    assert last["seen"] == pytest.approx(1 / 3)
    assert last["median distance (m)"] == pytest.approx(5.0)
    assert last["within 1 m"] == 0


def test_summary_rows():
    frames = pd.DataFrame(
        {
            "frame": [1, 2, 3],  # frame 4 is missing
            "period": [1, 1, 1],
            "time_s": [0.0, 0.1, 0.2],
            "n_players": [22, 21, 0],
            "ball_x": [0.0, 0.0, None],
            "ball_detected": pd.array([True, False, None], dtype="boolean"),
        }
    )
    positions = positions_frame(
        [
            (1, 1, 10, 48.0, 0.0, True),
            (1, 1, 20, -48.0, 0.0, True),
            (2, 1, 10, 48.0, 0.0, False),
            (2, 1, 99, 0.0, 0.0, False),  # player 99 is not in the roster
        ]
    )
    events = pd.DataFrame(
        [
            possession(1, 10, "right_to_left", (1, 1), (-48.0, 0.0), (-44.0, 0.0)),
            possession(1, 10, "left_to_right", (2, 2), (48.0, 0.0), (48.0, 0.0)),
        ]
    )

    quality = quality_row(two_team_match(), frames, positions, events)
    consistency = consistency_row(two_team_match(), frames, positions, events)

    assert quality == {
        "match": "Home v Away",
        "match id": "99",
        "time tracked": 0.5,
        "positions seen": 0.5,
        "nobody seen": 0.5,
        "ball seen": 0.5,
        "player on ball seen": 0.5,
    }
    assert consistency == {
        "match id": "99",
        "frames missing": 1,
        "tracked frames without 22 players": 1,
        "ids not in roster": 1,
        "keepers confirm direction": True,
        "event direction conflicts": 1,
        "event roster conflicts": 0,
        "first touch within 1 m": 1.0,
        "last touch within 1 m": 0.0,
    }
