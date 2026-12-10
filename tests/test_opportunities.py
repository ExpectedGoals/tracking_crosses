import pandas as pd
import pytest

from tracking_crosses.opportunities import find_opportunities

MATCH = {"match_id": 99, "pitch_length": 105, "pitch_width": 68}

# locations for a team attacking toward positive x
LEFT = (35.0, 28.0)  # in the left crossing area
RIGHT = (35.0, -28.0)
BOX = (44.0, 5.0)
MIDFIELD = (0.0, 0.0)


def possession(frames, start, end=None, team=1, **changes):
    row = {
        "event_type": "player_possession",
        "period": 1,
        "team_id": team,
        "team_shortname": f"Team {team}",
        "player_id": team * 10,
        "attacking_side": "left_to_right",
        "team_in_possession_phase_type": "finish",
        "game_state": "drawing",
        "frame_start": frames[0],
        "frame_end": frames[1],
        "x_start": start[0],
        "y_start": start[1],
        "x_end": (end or start)[0],
        "y_end": (end or start)[1],
        "start_type": "pass_reception",
        "end_type": "pass",
        "pass_outcome": "successful",
        "game_interruption_after": None,
        "player_targeted_x_pass": None,
        "player_targeted_y_pass": None,
        "player_targeted_x_reception": None,
        "player_targeted_y_reception": None,
    }
    return {**row, **changes}


def find(possessions, ball=None, track=None):
    """
    Runs find_opportunities on a made-up match.
    :param possessions: List. From possession.
    :param ball: Dictionary. The ball's (x, y) in some frames; it is at the center spot in the rest.
    :param track: Dictionary. Player 10's (x, y) by frame.
    :return: DataFrame.
    """
    ball = ball or {}
    track = track or {}
    numbers = range(1, 301)
    frames = pd.DataFrame(
        {
            "frame": numbers,
            "period": [1 if n <= 200 else 2 for n in numbers],
            "ball_x": pd.array([ball.get(n, (0.0, 0.0))[0] for n in numbers], dtype="Float64"),
            "ball_y": pd.array([ball.get(n, (0.0, 0.0))[1] for n in numbers], dtype="Float64"),
        }
    )
    positions = pd.DataFrame(
        {
            "frame": list(track),
            "player_id": [10] * len(track),
            "x": [xy[0] for xy in track.values()],
            "y": [xy[1] for xy in track.values()],
        }
    )
    return find_opportunities(MATCH, frames, positions, pd.DataFrame(possessions))


def test_passes_inside_the_crossing_area_stay_in_one_opportunity():
    found = find(
        [
            possession((10, 12), LEFT),
            possession((20, 25), LEFT, player_id=11),
            possession((30, 35), MIDFIELD, player_id=12),
        ]
    )

    assert found.to_dict("records") == [
        {
            "opportunity_id": "99_1",
            "match_id": 99,
            "period": 1,
            "team_id": 1,
            "team": "Team 1",
            "attacking_side": "left_to_right",
            "wing": "left",
            "game_state": "drawing",
            "started": "received a pass",
            "ended": "played elsewhere",
            "start_frame": 10,
            "end_frame": 25,
            "seconds": pytest.approx(1.5),
            "arrival_frame": None,
            "start_player_id": 10,
            "end_player_id": 11,
        }
    ]


@pytest.mark.parametrize(
    "last_touch, next_touch, ended",
    [
        ({}, possession((30, 35), MIDFIELD), "played elsewhere"),
        ({"pass_outcome": "unsuccessful"}, possession((30, 35), MIDFIELD, team=2), "lost"),
        ({"end_type": "possession_loss"}, possession((30, 35), LEFT, team=2), "lost"),
        # the teammate's throw-in reception shows the ball was lost out of play, not kept
        ({"game_interruption_after": "throw_in_for"}, possession((30, 35), LEFT), "stoppage"),
        ({}, possession((210, 215), LEFT, period=2), "stoppage"),
        ({"end_type": "shot"}, possession((30, 35), LEFT), "shot"),
    ],
)
def test_endings(last_touch, next_touch, ended):
    found = find([possession((10, 20), LEFT, **last_touch), next_touch])

    assert found["ended"].iloc[0] == ended
    assert found["end_frame"].iloc[0] == 20
    assert found["arrival_frame"].isna().all()


def test_a_cross_the_defense_wins_still_counts_as_passed_into_the_box():
    found = find(
        [
            possession((10, 20), LEFT, pass_outcome="unsuccessful"),
            possession((35, 35), (-44.0, -5.0), team=2),
        ],
        ball={30: BOX},
    )

    assert found["ended"].tolist() == ["passed into the box"]
    assert found["end_frame"].tolist() == [20]
    assert found["arrival_frame"].tolist() == [35]


@pytest.mark.parametrize("moment", ["pass", "reception"])
def test_a_blocked_cross_counts_if_it_was_meant_for_a_player_in_a_zone(moment):
    outside_edge = {f"player_targeted_x_{moment}": 33.0, f"player_targeted_y_{moment}": 0.0}
    found = find(
        [
            possession((10, 20), LEFT, pass_outcome="unsuccessful", **outside_edge),
            possession((22, 22), (-35.0, -28.0), team=2),
        ]
    )

    assert found["ended"].tolist() == ["passed into the box"]


def test_a_blocked_cross_that_comes_back_starts_a_new_opportunity():
    found = find(
        [
            possession(
                (10, 20),
                LEFT,
                pass_outcome="unsuccessful",
                player_targeted_x_pass=44,
                player_targeted_y_pass=0,
            ),
            possession((25, 30), LEFT, start_type="keep_possession"),
        ]
    )

    assert found["started"].tolist() == ["received a pass", "other"]
    assert found["start_frame"].tolist() == [10, 25]


def test_game_state_comes_from_the_start_of_the_opportunity():
    found = find(
        [
            possession((10, 12), LEFT, game_state="losing"),
            possession((20, 25), LEFT, player_id=11),
            possession((30, 35), MIDFIELD, player_id=12),
        ]
    )

    assert found["game_state"].tolist() == ["losing"]


def test_a_loose_ball_a_teammate_picks_up_in_the_area_stays_in_one_opportunity():
    found = find(
        [
            possession((10, 20), LEFT, end_type="possession_loss", pass_outcome=None),
            possession((25, 30), LEFT, start_type="keep_possession"),
        ]
    )

    assert found["start_frame"].tolist() == [10]
    assert found["end_frame"].tolist() == [30]


def test_a_completed_pass_inside_the_crossing_area_may_clip_the_box():
    found = find([possession((10, 20), LEFT), possession((30, 35), LEFT)], ball={25: BOX})

    assert found["end_frame"].tolist() == [35]


@pytest.mark.parametrize(
    "ball",
    [
        {20: BOX},  # at the pass itself, before it goes anywhere
        {36: BOX},  # after the next touch
        {22: (53.0, 25.0), 25: BOX},  # after crossing the goal line
        {22: (35.0, 35.0), 25: BOX},  # after crossing the touchline
    ],
)
def test_the_ball_only_counts_while_the_pass_is_in_play(ball):
    found = find([possession((10, 20), LEFT), possession((35, 36), MIDFIELD)], ball=ball)

    assert found["ended"].tolist() == ["played elsewhere"]


def test_a_pass_is_followed_for_four_seconds_and_not_into_the_next_period():
    corner_next = {"game_interruption_after": "corner_for"}

    assert find([possession((10, 20), LEFT, **corner_next)], ball={60: BOX})["ended"].tolist() == [
        "passed into the box"
    ]
    assert find([possession((10, 20), LEFT, **corner_next)], ball={61: BOX})["ended"].tolist() == ["stoppage"]
    assert find([possession((180, 190), LEFT)], ball={205: BOX})["ended"].tolist() == ["stoppage"]


@pytest.mark.parametrize(
    "touch_frame, interruption, arrival",
    [(60, None, 60), (61, None, None), (40, "corner_for", None)],
)
def test_arrival_is_the_next_touch_within_four_seconds_unless_play_stops(touch_frame, interruption, arrival):
    found = find(
        [
            possession((10, 20), LEFT, game_interruption_after=interruption),
            possession((touch_frame, touch_frame + 5), BOX),
        ],
        ball={25: BOX},
    )

    assert found["ended"].tolist() == ["passed into the box"]
    assert found["arrival_frame"].tolist() == [arrival if arrival else pd.NA]


def test_dribbling_in_and_out():
    found = find(
        [possession((10, 14), MIDFIELD, end=BOX)],
        track={11: (17.0, 28.0), 12: (18.0, 28.0), 13: (40.0, 28.0), 14: (99.0, 99.0)},
    )

    assert found["started"].tolist() == ["dribbled in"]
    assert found["ended"].tolist() == ["dribbled into the box"]
    assert found["start_frame"].tolist() == [12]
    assert found["end_frame"].tolist() == [14]  # the event file's last touch, not the tracking's


def test_dribbling_out_but_not_into_the_box():
    found = find([possession((10, 12), LEFT, end=(30.0, 10.0))])

    assert found["ended"].tolist() == ["dribbled elsewhere"]
    assert found["end_frame"].tolist() == [12]


def test_a_missing_location_does_not_end_an_opportunity():
    found = find(
        [
            possession((10, 12), LEFT, end=(None, None)),
            possession((20, 25), (None, None), end=LEFT),
            possession((30, 35), MIDFIELD),
        ]
    )

    assert found["start_frame"].tolist() == [10]
    assert found["end_frame"].tolist() == [25]


def test_a_switch_to_the_other_wing_starts_a_new_opportunity():
    found = find(
        [possession((10, 20), LEFT), possession((40, 45), RIGHT), possession((50, 55), MIDFIELD)],
        ball={30: BOX},
    )

    assert found["wing"].tolist() == ["left", "right"]
    assert found["ended"].tolist() == ["passed into the box", "played elsewhere"]


def test_set_plays_are_left_out():
    found = find(
        [
            possession((10, 20), LEFT, team_in_possession_phase_type="set_play"),
            possession((30, 35), MIDFIELD),
            possession((40, 45), RIGHT, start_type="recovery"),
            possession((50, 55), MIDFIELD),
        ]
    )

    assert found["opportunity_id"].tolist() == ["99_1"]
    assert found["started"].tolist() == ["won the ball"]


def test_an_unknown_start_type_raises():
    with pytest.raises(KeyError, match="drop_ball"):
        find([possession((10, 20), LEFT, start_type="drop_ball")])


def test_a_match_with_no_opportunities():
    assert find([possession((10, 20), MIDFIELD)]).empty


def test_teams_attacking_right_to_left():
    # event coordinates are already turned around; the tracking's are not
    side = {"attacking_side": "right_to_left"}
    found = find(
        [possession((10, 20), MIDFIELD, end=LEFT, **side), possession((30, 35), MIDFIELD, **side)],
        ball={25: (-BOX[0], -BOX[1])},
        track={15: (-35.0, -28.0)},
    )

    assert found["wing"].tolist() == ["left"]
    assert found["start_frame"].tolist() == [15]
    assert found["ended"].tolist() == ["passed into the box"]
