"""Follows every attacker through each crossing opportunity: where he is, in which zone, and whether he was
seen on camera."""

import numpy as np
import pandas as pd

from tracking_crosses.load import FRAME_SECONDS
from tracking_crosses.opportunities import possession_sequence
from tracking_crosses.zones import attack_sign, box_zone


def opportunity_frames(opportunities):
    """
    Lists the frames to look at: every frame of each opportunity, and the one in which a cross arrives.
    :param opportunities: DataFrame. From find_opportunities.
    :return: DataFrame. One row per opportunity per frame: opportunity_id, team_id, attacking_side, wing,
             frame, seconds (since the start), is_start, is_end, is_arrival. A one-frame opportunity has
             is_start and is_end on the same row.
    """
    rows = []
    for opp in opportunities.itertuples():
        wanted = list(range(opp.start_frame, opp.end_frame + 1))
        if pd.notna(opp.arrival_frame):
            wanted.append(opp.arrival_frame)
        for frame in wanted:
            rows.append(
                {
                    "opportunity_id": opp.opportunity_id,
                    "team_id": opp.team_id,
                    "attacking_side": opp.attacking_side,
                    "wing": opp.wing,
                    "frame": frame,
                    "seconds": round((frame - opp.start_frame) * FRAME_SECONDS, 1),
                    "is_start": frame == opp.start_frame,
                    "is_end": frame == opp.end_frame,
                    "is_arrival": frame > opp.end_frame,
                }
            )
    return pd.DataFrame(rows)


def track_attackers(match, positions, events, opportunities):
    """
    Places every attacker except the goalkeeper in each frame of each opportunity. Frames with no tracking
    have no rows.
    :param match: Dictionary. From load_match.
    :param positions: DataFrame. From load_tracking.
    :param events: DataFrame. From load_events.
    :param opportunities: DataFrame. From find_opportunities, for this match.
    :return: DataFrame. One row per attacker per frame: opportunity_id, frame, seconds, is_start, is_end,
             is_arrival, player_id, role, position_group, depth (meters from the goal line), lateral (meters
             from an imaginary line drawn between the middle of the two goals, positive on the ball's side),
             zone, on_ball (whether he has the ball or touched it last), seen (on camera rather than
             extrapolated).
    """
    outfield = match["players"].loc[
        match["players"]["role"] != "GK", ["player_id", "team_id", "role", "position_group"]
    ]
    df = opportunity_frames(opportunities).merge(positions, on="frame")
    df = df.merge(outfield, on=["player_id", "team_id"])

    sign = df["attacking_side"].map(attack_sign)
    ball_side = df["wing"].map({"left": 1, "right": -1})
    df["depth"] = (match["pitch_length"] / 2 - df["x"] * sign).round(2)
    df["lateral"] = (df["y"] * sign * ball_side).round(2)
    df["zone"] = box_zone(df["depth"], df["lateral"])

    possessions = possession_sequence(events)
    latest = np.searchsorted(possessions["frame_start"], df["frame"], side="right") - 1
    df["on_ball"] = possessions["player_id"].to_numpy()[latest] == df["player_id"]

    df = df.rename(columns={"is_detected": "seen"})
    df = df.sort_values(["opportunity_id", "frame", "player_id"]).reset_index(drop=True)
    return df[
        [
            "opportunity_id",
            "frame",
            "seconds",
            "is_start",
            "is_end",
            "is_arrival",
            "player_id",
            "role",
            "position_group",
            "depth",
            "lateral",
            "zone",
            "on_ball",
            "seen",
        ]
    ]
