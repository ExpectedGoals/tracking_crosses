"""Pitch areas for the crossing analysis: the crossing area, where an opportunity happens, and the ten zones
in and around the penalty box that attackers fill.

Locations are in meters. Depth is the distance from the goal line being attacked. Lateral is the distance
from an imaginary line drawn between the middle of the two goals; for the ten zones it is positive on the
ball's side of the pitch.
"""

import numpy as np

YARD = 0.9144  # meters

# distances from an imaginary line drawn between the middle of the two goals
POST = 4 * YARD
SIX_YARD_BOX_EDGE = 10 * YARD
PENALTY_BOX_EDGE = 22 * YARD

# distances from the goal line
SIX_YARDS = 6 * YARD
TWELVE_YARDS = 12 * YARD
EIGHTEEN_YARDS = 18 * YARD
TWENTY_FOUR_YARDS = 24 * YARD

BOX_ZONES = [
    "Far Zone",
    "Near Zone",
    "Far Post 1",
    "Far Post 2",
    "Goal Front 1",
    "Goal Front 2",
    "Near Post 1",
    "Near Post 2",
    "Inside Edge",
]
ZONES = BOX_ZONES + ["Outside Edge"]
ELSEWHERE = "Elsewhere"


def attack_sign(attacking_side):
    """
    What to multiply tracking coordinates by so that a team attacks toward positive x, as event coordinates
    do.
    :param attacking_side: String. 'left_to_right' or 'right_to_left'.
    :return: Integer. 1 or -1.
    """
    return {"left_to_right": 1, "right_to_left": -1}[attacking_side]


def crossing_wing(x, y, pitch_length):
    """
    Which wing's crossing area a location is in: the attacking third, wider than the penalty box.
    :param x: Float. Meters from the center spot, with the team attacking toward positive x.
    :param y: Float. Meters from the center spot, positive to the attacking team's left.
    :param pitch_length: Float.
    :return: String. 'left' or 'right', or None outside the crossing area.
    """
    if x <= pitch_length / 6 or abs(y) <= PENALTY_BOX_EDGE:
        return None
    return "left" if y > 0 else "right"


def box_zone(depth, lateral):
    """
    Which of the ten zones each location is in.
    :param depth: Array of floats. Meters from the goal line.
    :param lateral: Array of floats. Meters from an imaginary line drawn between the middle of the two goals,
                    positive on the ball's side.
    :return: Array of strings from ZONES, or ELSEWHERE.
    """
    depth = np.asarray(depth, dtype=float)
    lateral = np.asarray(lateral, dtype=float)
    width = np.abs(lateral)

    on_pitch = depth >= 0
    near_side = lateral > 0
    front = on_pitch & (depth <= SIX_YARDS)
    middle = (depth > SIX_YARDS) & (depth <= TWELVE_YARDS)
    back = (depth > TWELVE_YARDS) & (depth <= EIGHTEEN_YARDS)
    outside = (depth > EIGHTEEN_YARDS) & (depth <= TWENTY_FOUR_YARDS)

    side = on_pitch & (depth <= EIGHTEEN_YARDS) & (width > SIX_YARD_BOX_EDGE) & (width <= PENALTY_BOX_EDGE)
    post = (width > POST) & (width <= SIX_YARD_BOX_EDGE)
    goal = width <= POST
    six_yard_width = width <= SIX_YARD_BOX_EDGE

    return np.select(
        [
            side & ~near_side,
            side & near_side,
            post & ~near_side & front,
            post & ~near_side & middle,
            goal & front,
            goal & middle,
            post & near_side & front,
            post & near_side & middle,
            six_yard_width & back,
            six_yard_width & outside,
        ],
        ZONES,
        default=ELSEWHERE,
    )
