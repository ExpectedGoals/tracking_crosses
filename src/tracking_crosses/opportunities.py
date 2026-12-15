"""Finds crossing opportunities: spells in which a team has the ball in the crossing area on one wing.

An opportunity starts when a player has the ball in the crossing area, however he got it, and continues
through passes to teammates in the same crossing area. It ends in one of these ways:
    passed into the box    the ball enters one of the ten zones, or was meant for a player in one, whether or
                           not a teammate gets it
    dribbled into the box  the player carries it into the penalty box
    dribbled elsewhere     the player carries it out of the crossing area, but not into the box
    played elsewhere       a teammate has it next, outside the crossing area
    lost                   the other team has it next
    shot                   the player shoots from the crossing area
    stoppage               play stops, or the half ends
"""

import pandas as pd

from tracking_crosses.load import FRAME_SECONDS
from tracking_crosses.zones import (
    EIGHTEEN_YARDS,
    ELSEWHERE,
    attack_sign,
    box_zone,
    crossing_wing,
)

MAX_FLIGHT_SECONDS = 4.0  # a first touch later than this is not the cross arriving

# SkillCorner's start_type for a possession that begins in the crossing area, as how the ball got there
STARTS = {
    "pass_reception": "received a pass",
    "throw_in_reception": "throw-in",
    "recovery": "won the ball",
    "pass_interception": "won the ball",
    "throw_in_interception": "won the ball",
    "goal_kick_interception": "won the ball",
    "free_kick_interception": "won the ball",
    "corner_interception": "won the ball",
    "keep_possession": "other",
    "free_kick_reception": "received a pass",
    "goal_kick_reception": "received a pass",
    "corner_reception": "received a pass",
    "unknown": "other",
}


def possession_sequence(events):
    """
    The player possessions in an event file, in order.
    :param events: DataFrame. From load_events.
    :return: DataFrame. Indexed from 0.
    """
    possessions = events[events["event_type"] == "player_possession"]
    return possessions.sort_values(["frame_start", "frame_end"]).reset_index(drop=True)


def carrier_path(possession, tracks):
    """
    Where a player is while he has the ball, with his team attacking toward positive x. The first and last
    touches use the event file's locations and the frames between them use the tracking.
    :param possession: Named tuple. A row of possession_sequence.
    :param tracks: Dictionary. Each player id's positions, indexed by frame.
    :return: List. (frame, x, y) tuples in frame order, without frames that have no location.
    """
    sign = attack_sign(possession.attacking_side)
    path = {}
    if possession.player_id in tracks:
        track = tracks[possession.player_id].loc[possession.frame_start : possession.frame_end]
        for frame, x, y in zip(track.index, track["x"], track["y"]):
            path[frame] = (x * sign, y * sign)
    for frame, x, y in [
        (possession.frame_start, possession.x_start, possession.y_start),
        (possession.frame_end, possession.x_end, possession.y_end),
    ]:
        if pd.notna(x):
            path[frame] = (x, y)
    return [(frame, x, y) for frame, (x, y) in sorted(path.items())]


def in_a_zone(x, y, pitch_length):
    """
    Whether a location is in any of the ten zones.
    :param x: Float. Meters from the center spot, with the team attacking toward positive x.
    :param y: Float. Either side, since the zones are symmetrical.
    :param pitch_length: Float.
    :return: Boolean. False for a missing location.
    """
    if pd.isna(x):
        return False
    return bool(box_zone(pitch_length / 2 - x, y) != ELSEWHERE)


def ball_enters_a_zone(possession, following, frames, match):
    """
    Whether the ball goes into any of the ten zones between a pass and the next touch. It is followed for at
    most MAX_FLIGHT_SECONDS and not after it leaves the pitch.
    :param possession: Named tuple. The possession that ends in the pass.
    :param following: Named tuple. The next possession in the period, or None.
    :param frames: DataFrame. From load_tracking, indexed by frame.
    :param match: Dictionary. From load_match.
    :return: Boolean.
    """
    last_frame = possession.frame_end + round(MAX_FLIGHT_SECONDS / FRAME_SECONDS)
    if following is not None:
        last_frame = min(last_frame, following.frame_start)
    flight = frames.loc[possession.frame_end + 1 : last_frame]
    flight = flight[(flight["period"] == possession.period) & flight["ball_x"].notna()]

    sign = attack_sign(possession.attacking_side)
    for x, y in zip(flight["ball_x"] * sign, flight["ball_y"] * sign):
        if abs(x) > match["pitch_length"] / 2 or abs(y) > match["pitch_width"] / 2:
            return False
        if in_a_zone(x, y, match["pitch_length"]):
            return True
    return False


def passed_into_the_box(possession, following, frames, match):
    """
    Whether a pass enters one of the ten zones or was meant for a player in one, at the pass or the reception.
    :param possession: Named tuple. The possession that ends in the pass.
    :param following: Named tuple. The next possession in the period, or None.
    :param frames: DataFrame. From load_tracking, indexed by frame.
    :param match: Dictionary. From load_match.
    :return: Boolean.
    """
    length = match["pitch_length"]
    return (
        in_a_zone(possession.player_targeted_x_pass, possession.player_targeted_y_pass, length)
        or in_a_zone(possession.player_targeted_x_reception, possession.player_targeted_y_reception, length)
        or ball_enters_a_zone(possession, following, frames, match)
    )


def ending_after_last_touch(possession, following, next_wing, wing, frames, match):
    """
    How an opportunity ends when the player's possession ends inside the crossing area.
    :param possession: Named tuple. The possession that just ended.
    :param following: Named tuple. The next possession in the period, or None.
    :param next_wing: String. The crossing area the next possession starts in, or None.
    :param wing: String. The opportunity's wing.
    :param frames: DataFrame. From load_tracking, indexed by frame.
    :param match: Dictionary. From load_match.
    :return: String. One of the endings in the module docstring, or None if the opportunity continues.
    """
    stopped = following is None or pd.notna(possession.game_interruption_after)
    teammate_next = not stopped and following.team_id == possession.team_id
    stays_in_area = teammate_next and next_wing == wing

    if possession.end_type == "pass":
        # a completed pass inside the crossing area is no cross, even if the ball clips the box on the way
        if stays_in_area and possession.pass_outcome == "successful":
            return None
        if passed_into_the_box(possession, following, frames, match):
            return "passed into the box"
    if possession.end_type == "shot":
        return "shot"
    if stays_in_area:
        return None
    if stopped:
        return "stoppage"
    return "played elsewhere" if teammate_next else "lost"


def arrival_frame(possession, following):
    """
    When a pass into the box arrives: the next touch by either team.
    :param possession: Named tuple. The possession that ends in the pass.
    :param following: Named tuple. The next possession in the period, or None.
    :return: Integer, or None if play stops first or the touch comes after MAX_FLIGHT_SECONDS.
    """
    if following is None or pd.notna(possession.game_interruption_after):
        return None
    if following.frame_start - possession.frame_end > round(MAX_FLIGHT_SECONDS / FRAME_SECONDS):
        return None
    return following.frame_start


def find_opportunities(match, frames, positions, events):
    """
    Finds every crossing opportunity in a match, leaving out those that start during a set play. Each ends at
    the last touch in the crossing area, or at the first frame outside it if the ball is dribbled out.
    :param match: Dictionary. From load_match.
    :param frames: DataFrame. From load_tracking.
    :param positions: DataFrame. From load_tracking.
    :param events: DataFrame. From load_events.
    :return: DataFrame. One row per opportunity: opportunity_id, match_id, period, team_id, team,
             attacking_side, wing, game_state (the attacking team's, when it starts), started, ended,
             start_frame, end_frame, seconds, arrival_frame (missing unless a pass into the box arrives),
             start_player_id, end_player_id.
    """
    frames = frames.set_index("frame")
    tracks = {player_id: track.set_index("frame") for player_id, track in positions.groupby("player_id")}
    length = match["pitch_length"]
    possessions = list(possession_sequence(events).itertuples())
    paths = [carrier_path(possession, tracks) for possession in possessions]

    rows = []
    current = None
    for i, possession in enumerate(possessions):
        following = None
        next_wing = None
        if i + 1 < len(possessions) and possessions[i + 1].period == possession.period:
            following = possessions[i + 1]
            if paths[i + 1]:
                _, next_x, next_y = paths[i + 1][0]
                next_wing = crossing_wing(next_x, next_y, length)

        for frame, x, y in paths[i]:
            wing = crossing_wing(x, y, length)
            if current is None and wing is not None:
                dribbled = frame > paths[i][0][0]
                current = {
                    "match_id": match["match_id"],
                    "period": possession.period,
                    "team_id": possession.team_id,
                    "team": possession.team_shortname,
                    "attacking_side": possession.attacking_side,
                    "wing": wing,
                    "game_state": possession.game_state,
                    "started": "dribbled in" if dribbled else STARTS[possession.start_type],
                    "set_play": possession.team_in_possession_phase_type == "set_play",
                    "start_frame": frame,
                    "start_player_id": possession.player_id,
                }
            elif current is not None and wing is None:
                # this far forward, anywhere outside the crossing areas is inside the width of the box
                in_box = length / 2 - x <= EIGHTEEN_YARDS
                ended = "dribbled into the box" if in_box else "dribbled elsewhere"
                rows.append(
                    {**current, "ended": ended, "end_frame": frame, "end_player_id": possession.player_id}
                )
                current = None

        if current is None:
            continue
        ended = ending_after_last_touch(possession, following, next_wing, current["wing"], frames, match)
        if ended is None:
            continue
        arrival = arrival_frame(possession, following) if ended == "passed into the box" else None
        rows.append(
            {
                **current,
                "ended": ended,
                "end_frame": possession.frame_end,
                "end_player_id": possession.player_id,
                "arrival_frame": arrival,
            }
        )
        current = None

    columns = [
        "opportunity_id",
        "match_id",
        "period",
        "team_id",
        "team",
        "attacking_side",
        "wing",
        "game_state",
        "started",
        "ended",
        "start_frame",
        "end_frame",
        "seconds",
        "arrival_frame",
        "start_player_id",
        "end_player_id",
    ]
    table = pd.DataFrame(rows, columns=[*columns, "set_play"])
    table = table[~table["set_play"].astype(bool)].reset_index(drop=True)
    table["opportunity_id"] = [f"{match['match_id']}_{n}" for n in range(1, len(table) + 1)]
    table["seconds"] = (table["end_frame"] - table["start_frame"]) * FRAME_SECONDS
    table["arrival_frame"] = table["arrival_frame"].astype("Int64")
    return table[columns]
