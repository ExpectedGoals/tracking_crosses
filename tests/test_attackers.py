import pandas as pd
import pytest

from tracking_crosses.attackers import track_attackers

MATCH = {
    "pitch_length": 105,
    "players": pd.DataFrame(
        {
            "player_id": [10, 11, 12, 20],
            "team_id": [1, 1, 1, 2],
            "role": ["LW", "CF", "GK", "CB"],
            "position_group": ["Wide Attacker", "Center Forward", "Other", "Central Defender"],
        }
    ),
}


def opportunity(wing="left", side="left_to_right", start=100, end=102, arrival=None):
    table = pd.DataFrame(
        {
            "opportunity_id": ["99_1"],
            "team_id": [1],
            "attacking_side": [side],
            "wing": [wing],
            "start_frame": [start],
            "end_frame": [end],
            "arrival_frame": [arrival],
        }
    )
    return table.astype({"arrival_frame": "Int64"})


def positions(player_frames):
    rows = [(frame, 1, player, x, y, seen) for player, frame, x, y, seen in player_frames]
    return pd.DataFrame(rows, columns=["frame", "period", "player_id", "x", "y", "is_detected"])


EVENTS = pd.DataFrame(
    {
        "event_type": ["player_possession", "off_ball_run", "player_possession", "player_possession"],
        "player_id": [10, 11, 11, 20],
        "frame_start": [95, 100, 102, 110],
        "frame_end": [101, 101, 102, 112],
    }
)


def test_only_the_attacking_teams_outfield_players_are_tracked():
    everyone = positions([(player, 100, 0.0, 0.0, True) for player in [10, 11, 12, 20]])

    table = track_attackers(MATCH, everyone, EVENTS, opportunity())

    assert table["player_id"].tolist() == [10, 11]
    assert table["role"].tolist() == ["LW", "CF"]
    assert table["position_group"].tolist() == ["Wide Attacker", "Center Forward"]


def test_frames_run_from_start_to_end_plus_the_arrival():
    striker = positions([(11, frame, 0.0, 0.0, True) for frame in range(95, 120) if frame != 101])

    table = track_attackers(MATCH, striker, EVENTS, opportunity(arrival=110))

    assert table["frame"].tolist() == [100, 102, 110]  # frame 101 has no tracking
    assert table["seconds"].tolist() == [0.0, 0.2, 1.0]
    assert table["is_start"].tolist() == [True, False, False]
    assert table["is_end"].tolist() == [False, True, False]
    assert table["is_arrival"].tolist() == [False, False, True]


def test_a_one_frame_opportunity_starts_and_ends_on_the_same_row():
    striker = positions([(11, 100, 0.0, 0.0, True)])

    table = track_attackers(MATCH, striker, EVENTS, opportunity(end=100))

    assert table[["is_start", "is_end"]].to_numpy().tolist() == [[True, True]]


# the near post is at positive y when the ball is on the left of a team attacking toward positive x
@pytest.mark.parametrize(
    "wing, side, x, y",
    [
        ("left", "left_to_right", 44.5, 6.0),
        ("right", "left_to_right", 44.5, -6.0),
        ("left", "right_to_left", -44.5, -6.0),
        ("right", "right_to_left", -44.5, 6.0),
    ],
)
def test_the_near_post_is_on_the_balls_side(wing, side, x, y):
    striker = positions([(11, 100, x, y, True)])

    row = track_attackers(MATCH, striker, EVENTS, opportunity(wing, side)).iloc[0]

    assert row["depth"] == pytest.approx(8.0)
    assert row["lateral"] == pytest.approx(6.0)
    assert row["zone"] == "Near Post 2"


def test_on_ball_follows_the_latest_possession():
    both = positions(
        [(player, frame, 0.0, 0.0, True) for player in [10, 11] for frame in [100, 101, 102, 110]]
    )

    table = track_attackers(MATCH, both, EVENTS, opportunity(arrival=110))

    # player 11 takes over at frame 102, and the other team has it when the cross arrives
    on_ball = table[table["on_ball"]]
    assert list(zip(on_ball["frame"], on_ball["player_id"])) == [(100, 10), (101, 10), (102, 11)]


def test_seen_says_whether_the_position_was_on_camera():
    striker = positions([(11, 100, 0.0, 0.0, True), (11, 101, 0.0, 0.0, False)])

    assert track_attackers(MATCH, striker, EVENTS, opportunity())["seen"].tolist() == [True, False]
