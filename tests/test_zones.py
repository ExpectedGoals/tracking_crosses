import numpy as np
import pytest

from tracking_crosses.zones import BOX_ZONES, ELSEWHERE, YARD, ZONES, attack_sign, box_zone, crossing_wing


@pytest.mark.parametrize(
    "zone, yards_from_goal_line, yards_to_ball_side",
    [
        ("Far Zone", 9, -16),
        ("Near Zone", 9, 16),
        ("Far Post 1", 3, -7),
        ("Far Post 2", 9, -7),
        ("Goal Front 1", 3, 0),
        ("Goal Front 2", 9, 0),
        ("Near Post 1", 3, 7),
        ("Near Post 2", 9, 7),
        ("Inside Edge", 15, 0),
        ("Outside Edge", 21, 0),
        (ELSEWHERE, -1, 0),  # behind the goal
        (ELSEWHERE, 25, 0),
        (ELSEWHERE, 9, 23),
        (ELSEWHERE, 21, 11),  # beside the Outside Edge
        (ELSEWHERE, 21, -11),
    ],
)
def test_box_zone(zone, yards_from_goal_line, yards_to_ball_side):
    assert box_zone(yards_from_goal_line * YARD, yards_to_ball_side * YARD) == zone


def test_zones_have_the_right_sizes_and_fill_the_box():
    # the center of every half-yard square in and around the box
    depth, lateral = np.meshgrid(np.arange(-5, 30, 0.5) + 0.25, np.arange(-30, 30, 0.5) + 0.25)
    zones = box_zone(depth * YARD, lateral * YARD)

    in_box = (depth > 0) & (depth < 18) & (np.abs(lateral) < 22)
    assert np.isin(zones[in_box], BOX_ZONES).all()
    assert not np.isin(zones[~in_box], BOX_ZONES).any()
    square_yards = {zone: (zones == zone).sum() / 4 for zone in ZONES}
    assert square_yards == {
        "Far Zone": 12 * 18,
        "Near Zone": 12 * 18,
        "Far Post 1": 6 * 6,
        "Far Post 2": 6 * 6,
        "Goal Front 1": 8 * 6,
        "Goal Front 2": 8 * 6,
        "Near Post 1": 6 * 6,
        "Near Post 2": 6 * 6,
        "Inside Edge": 20 * 6,
        "Outside Edge": 20 * 6,
    }


def test_crossing_wing():
    # on a 105 m pitch the attacking third starts 17.5 m past halfway
    assert crossing_wing(17.6, 20.2, 105) == "left"
    assert crossing_wing(18, -21, 105) == "right"
    assert crossing_wing(17.4, 21, 105) is None
    assert crossing_wing(18, 20, 105) is None
    assert crossing_wing(-40, 21, 105) is None


def test_attack_sign():
    assert attack_sign("left_to_right") == 1
    assert attack_sign("right_to_left") == -1
