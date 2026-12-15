"""Builds the model's examples: one row per attacker without the ball when a crossing opportunity starts, with
what is known at that moment and whether he is in the box when the opportunity ends.

Locations follow zones.py: depth is meters from the goal line being attacked, and lateral is meters from
an imaginary line drawn between the middle of the two goals, positive on the ball's side.
"""

import numpy as np

from tracking_crosses.load import FRAME_SECONDS
from tracking_crosses.zones import BOX_ZONES, attack_sign, box_zone

# meters; farther back, attackers almost never reach the box before the opportunity ends
MAX_START_DEPTH = 45.0
VELOCITY_FRAMES = 5  # movement is measured over the half-second before the start


def oriented(positions, opportunities, frame_column):
    """
    Every tracked player at one frame of each opportunity, pivoted so the attacking team attacks toward
    positive x and positive lateral is the ball's side.
    :param positions: DataFrame. From load_tracking.
    :param opportunities: DataFrame. With opportunity_id, attacking_side, wing, period and frame_column.
    :param frame_column: String. The opportunities' column holding the frame to look at.
    :return: DataFrame. One row per opportunity per player tracked in that frame and period: opportunity_id,
             player_id, x, lateral, seen.
    """
    df = opportunities[["opportunity_id", "attacking_side", "wing", "period", frame_column]].merge(
        positions, left_on=[frame_column, "period"], right_on=["frame", "period"]
    )
    sign = df["attacking_side"].map(attack_sign)
    ball_side = df["wing"].map({"left": 1, "right": -1})
    df["x"] = df["x"] * sign
    df["lateral"] = df["y"] * sign * ball_side
    return df[["opportunity_id", "player_id", "x", "lateral", "is_detected"]].rename(
        columns={"is_detected": "seen"}
    )


def model_examples(match, positions, opportunities):
    """
    One row per attacker, other than the goalkeeper and the player on the ball, who is within MAX_START_DEPTH
    of the goal line when an opportunity starts. Every feature is measured at the start or before it. Speeds
    are missing when he has no position VELOCITY_FRAMES earlier in the same period, and the target is missing
    when the end frame has no tracking.
    :param match: Dictionary. From load_match.
    :param positions: DataFrame. From load_tracking.
    :param opportunities: DataFrame. From find_opportunities, for this match.
    :return: DataFrame: opportunity_id, match_id, team, player_id, position_group, seen, depth, lateral,
             speed_toward_goal, speed_toward_ball_side (m/s), nearest_defender (m, any opponent),
             defenders_goal_side (outfield opponents nearer the center of the goal than him), game_state,
             started, carrier_depth, carrier_lateral, carrier_nearest_defender (m), in_box_at_end.
    """
    half_length = match["pitch_length"] / 2
    players = match["players"].set_index("player_id")
    opps = opportunities.assign(prior_frame=opportunities["start_frame"] - VELOCITY_FRAMES)

    now = oriented(positions, opps, "start_frame")
    now["depth"] = half_length - now["x"]
    now["to_goal"] = np.hypot(now["depth"], now["lateral"])
    now = now.join(opps.set_index("opportunity_id")[["team_id", "start_player_id"]], on="opportunity_id")
    now["player_team"] = now["player_id"].map(players["team_id"])
    now["role"] = now["player_id"].map(players["role"])
    attacking = now["player_team"] == now["team_id"]

    carriers = now[attacking & (now["player_id"] == now["start_player_id"])]
    attackers = now[attacking & (now["player_id"] != now["start_player_id"]) & (now["role"] != "GK")]
    defenders = now[~attacking]

    # distances from each attacker and each carrier to every opponent in the same opportunity
    pairs = attackers.merge(defenders, on="opportunity_id", suffixes=("", "_d"))
    pairs["gap"] = np.hypot(pairs["depth"] - pairs["depth_d"], pairs["lateral"] - pairs["lateral_d"])
    pairs["goal_side"] = (pairs["to_goal_d"] < pairs["to_goal"]) & (pairs["role_d"] != "GK")
    by_attacker = pairs.groupby(["opportunity_id", "player_id"]).agg(
        nearest_defender=("gap", "min"), defenders_goal_side=("goal_side", "sum")
    )
    carrier_pairs = carriers.merge(defenders, on="opportunity_id", suffixes=("", "_d"))
    carrier_pairs["gap"] = np.hypot(
        carrier_pairs["depth"] - carrier_pairs["depth_d"],
        carrier_pairs["lateral"] - carrier_pairs["lateral_d"],
    )
    carrier = carriers.set_index("opportunity_id")[["depth", "lateral"]].add_prefix("carrier_")
    carrier["carrier_nearest_defender"] = carrier_pairs.groupby("opportunity_id")["gap"].min()

    before = oriented(positions, opps, "prior_frame").set_index(["opportunity_id", "player_id"])
    after = oriented(positions, opps, "end_frame")
    after["zone"] = box_zone(half_length - after["x"], after["lateral"])
    after = after.set_index(["opportunity_id", "player_id"])

    df = attackers[attackers["depth"] <= MAX_START_DEPTH].set_index(["opportunity_id", "player_id"])
    df = df.join(by_attacker)
    elapsed = VELOCITY_FRAMES * FRAME_SECONDS
    df["speed_toward_goal"] = (half_length - before["x"].reindex(df.index) - df["depth"]) / elapsed
    df["speed_toward_ball_side"] = (df["lateral"] - before["lateral"].reindex(df.index)) / elapsed
    df["in_box_at_end"] = (
        after["zone"].reindex(df.index).isin(BOX_ZONES).where(after["zone"].reindex(df.index).notna())
    )
    df["position_group"] = df.index.get_level_values("player_id").map(players["position_group"])
    df = df.reset_index().join(
        opps.set_index("opportunity_id")[["match_id", "team", "game_state", "started"]].join(carrier),
        on="opportunity_id",
    )
    df["defenders_goal_side"] = df["defenders_goal_side"].astype(int)
    df["in_box_at_end"] = df["in_box_at_end"].astype("boolean")
    df = df.sort_values(["opportunity_id", "player_id"]).reset_index(drop=True)
    return df[
        [
            "opportunity_id",
            "match_id",
            "team",
            "player_id",
            "position_group",
            "seen",
            "depth",
            "lateral",
            "speed_toward_goal",
            "speed_toward_ball_side",
            "nearest_defender",
            "defenders_goal_side",
            "game_state",
            "started",
            "carrier_depth",
            "carrier_lateral",
            "carrier_nearest_defender",
            "in_box_at_end",
        ]
    ]
