import numpy as np
import pandas as pd
import pytest

from tracking_crosses.features import model_examples

MATCH = {
    "pitch_length": 100,
    "players": pd.DataFrame(
        {
            "player_id": [1, 2, 3, 4, 5, 6, 7],
            "team_id": [1, 1, 1, 1, 2, 2, 2],
            "role": ["LB", "CF", "LW", "GK", "CB", "RB", "GK"],
            "position_group": [
                "Full Back",
                "Center Forward",
                "Wide Attacker",
                "Other",
                "Central Defender",
                "Full Back",
                "Other",
            ],
        }
    ),
}


def opportunity(side="left_to_right", wing="left", start=100, end=110, period=1):
    return pd.DataFrame(
        {
            "opportunity_id": ["99_1"],
            "match_id": [99],
            "period": [period],
            "team_id": [1],
            "team": ["Team 1"],
            "attacking_side": [side],
            "wing": [wing],
            "game_state": ["winning"],
            "started": ["received a pass"],
            "start_frame": [start],
            "end_frame": [end],
            "start_player_id": [1],
        }
    )


def positions(rows, period=1):
    return pd.DataFrame(
        [(frame, period, player, x, y, seen) for frame, player, x, y, seen in rows],
        columns=["frame", "period", "player_id", "x", "y", "is_detected"],
    )


# frame 100 is the start; locations for a team attacking toward positive x with the ball on the left (positive y)
START = [
    (100, 1, 30.0, 28.0, True),  # the left-back has the ball
    (100, 2, 25.0, 2.0, True),  # center forward: 25 m from the goal line, 2 m to the ball's side
    (100, 3, -10.0, 10.0, False),  # winger 60 m out: too far back to be an example
    (100, 4, 10.0, 0.0, True),  # own goalkeeper, pushed up for a late attack: never an example
    (100, 5, 40.0, 0.0, True),  # center-back between the striker and goal
    (100, 6, 33.0, 28.0, True),  # right-back, 3 m from the left-back
    (100, 7, 49.0, 0.0, True),  # opposing goalkeeper, on his line
]
BEFORE = [
    (95, 2, 22.0, 6.0, True)
]  # half a second earlier the striker was 3 m farther out and 4 m to the side
END = [(110, 2, 40.0, 1.0, True)]  # 10 m out, in Goal Front 2


def test_one_example_per_attacker_without_the_ball():
    table = model_examples(MATCH, positions(START + BEFORE + END), opportunity())

    assert table["player_id"].tolist() == [2]


def test_the_strikers_inputs():
    row = model_examples(MATCH, positions(START + BEFORE + END), opportunity()).iloc[0]

    assert row["position_group"] == "Center Forward"
    assert row["depth"] == pytest.approx(25.0)
    assert row["lateral"] == pytest.approx(2.0)
    assert row["speed_toward_goal"] == pytest.approx(6.0)
    assert row["speed_toward_ball_side"] == pytest.approx(-8.0)
    assert row["nearest_defender"] == pytest.approx(np.hypot(15, 2))
    assert row["defenders_goal_side"] == 1  # the center-back counts; the goalkeeper doesn't
    assert row["carrier_depth"] == pytest.approx(20.0)
    assert row["carrier_lateral"] == pytest.approx(28.0)
    assert row["carrier_nearest_defender"] == pytest.approx(3.0)
    assert row["started"] == "received a pass"
    assert row["game_state"] == "winning"
    assert bool(row["seen"]) is True
    assert bool(row["in_box_at_end"]) is True


@pytest.mark.parametrize(
    "side, wing, flip_x, flip_y",
    [
        ("left_to_right", "left", 1, 1),
        ("left_to_right", "right", 1, -1),
        ("right_to_left", "left", -1, -1),
        ("right_to_left", "right", -1, 1),
    ],
)
def test_the_same_situation_from_any_direction_and_wing(side, wing, flip_x, flip_y):
    def turn(rows):
        return [(f, p, x * flip_x, y * flip_y, s) for f, p, x, y, s in rows]

    row = model_examples(MATCH, positions(turn(START + BEFORE + END)), opportunity(side, wing)).iloc[0]

    assert (row["depth"], row["lateral"]) == pytest.approx((25.0, 2.0))
    assert (row["speed_toward_goal"], row["speed_toward_ball_side"]) == pytest.approx((6.0, -8.0))
    assert row["carrier_lateral"] == pytest.approx(28.0)
    assert bool(row["in_box_at_end"]) is True


def test_outside_the_box_at_the_end():
    row = model_examples(MATCH, positions(START + BEFORE + [(110, 2, 30.0, 0.0, True)]), opportunity()).iloc[
        0
    ]

    assert bool(row["in_box_at_end"]) is False


def test_missing_frames_leave_gaps_instead_of_guesses():
    row = model_examples(MATCH, positions(START), opportunity()).iloc[0]

    assert np.isnan(row["speed_toward_goal"])
    assert pd.isna(row["in_box_at_end"])


def test_speeds_never_reach_back_into_the_previous_period():
    first_half_frame = positions(BEFORE, period=1)
    second_half = positions(START + END, period=2)

    row = model_examples(MATCH, pd.concat([first_half_frame, second_half]), opportunity(period=2)).iloc[0]

    assert np.isnan(row["speed_toward_goal"])
