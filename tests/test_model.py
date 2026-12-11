import numpy as np
import pandas as pd
import pytest

from tracking_crosses.model import (
    STRIKER_CHANGES,
    held_out_predictions,
    match_resample,
    move_accuracy,
    player_comparison,
    prepare,
    scores,
    striker_effects,
    team_comparison,
)


def examples_frame(matches=4, per_match=80, seed=0):
    """Made-up model examples in which attackers closer to goal and running at it reach the box more often."""
    rng = np.random.default_rng(seed)
    n = matches * per_match
    depth = rng.uniform(2, 45, n)
    speed = rng.normal(1, 2, n)
    chance = 1 / (1 + np.exp(-(2.5 - 0.15 * depth + 0.6 * speed)))
    return pd.DataFrame(
        {
            "opportunity_id": [f"{m}_{i // 4}" for m in range(matches) for i in range(per_match)],
            "match_id": np.repeat(np.arange(matches), per_match),
            "team": np.where(np.repeat(np.arange(matches), per_match) % 2 == 0, "Team A", "Team B"),
            "player_id": rng.integers(1, 30, n),
            "position_group": rng.choice(["Center Forward", "Midfield", "Wide Attacker"], n),
            "seen": rng.random(n) < 0.8,
            "depth": depth,
            "lateral": rng.uniform(-20, 20, n),
            "speed_toward_goal": speed,
            "speed_toward_ball_side": rng.normal(0, 1, n),
            "nearest_defender": rng.uniform(1, 10, n),
            "defenders_goal_side": rng.integers(0, 10, n),
            "game_state": rng.choice(["drawing", "losing", "winning"], n),
            "started": rng.choice(["received a pass", "dribbled in"], n),
            "carrier_depth": rng.uniform(5, 40, n),
            "carrier_lateral": rng.uniform(21, 34, n),
            "carrier_nearest_defender": rng.uniform(1, 10, n),
            "in_box_at_end": rng.random(n) < chance,
        }
    )


def opportunities_frame(examples):
    ids = examples["opportunity_id"].unique()
    return pd.DataFrame(
        {"opportunity_id": ids, "ended": ["passed into the box" if i.endswith("_0") else "lost" for i in ids]}
    )


def test_prepare_drops_missing_inputs_and_adds_the_target_and_flags():
    examples = examples_frame()
    examples.loc[0, "speed_toward_goal"] = np.nan
    examples["in_box_at_end"] = examples["in_box_at_end"].astype("boolean")  # as features.py writes it
    examples.loc[1, "in_box_at_end"] = pd.NA
    examples.loc[2, ["depth", "lateral"]] = [5.0, -3.0]  # in Goal Front 1
    examples.loc[3, ["depth", "lateral"]] = [20.0, 0.0]  # in the Outside Edge, which is not in the box

    data, dropped = prepare(examples, opportunities_frame(examples))

    assert dropped == 2
    assert len(data) == len(examples) - 2
    assert set(data["y"]) == {0, 1}
    assert data.loc[0, "in_box_at_start"] == 1
    assert data.loc[1, "in_box_at_start"] == 0
    assert data.loc[0, "width"] == pytest.approx(3.0)
    assert data["seen"].isin([0, 1]).all()
    assert data.loc[data["opportunity_id"] == "0_0", "cross"].all()
    assert not data.loc[data["opportunity_id"] == "0_1", "cross"].any()


FITTED_ON = []  # the matches each RecordingModel was trained on, in order


class RecordingModel:
    """Predicts the training data's average and records which matches it was trained on."""

    def fit(self, data, y):
        FITTED_ON.append(set(data["match_id"]))
        self.rate = y.mean()
        return self

    def predict_proba(self, data):
        return np.column_stack([np.full(len(data), 1 - self.rate), np.full(len(data), self.rate)])


def test_held_out_predictions_never_come_from_a_model_that_saw_the_group():
    data = pd.DataFrame({"match_id": [1, 1, 2, 2, 3], "y": [1, 1, 0, 0, 0]})
    FITTED_ON.clear()

    predictions = held_out_predictions(RecordingModel, data, "match_id")

    assert FITTED_ON == [{2, 3}, {1, 3}, {1, 2}]
    assert predictions.tolist() == pytest.approx([0.0, 0.0, 2 / 3, 2 / 3, 0.5])


def test_scores_compare_with_always_saying_no():
    result = scores([0, 0, 0, 1], [0.1, 0.2, 0.6, 0.9])

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["always no"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["balanced accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    assert result["AUC"] == pytest.approx(1.0)


def test_move_accuracy_adds_up_the_chances_in_each_move():
    data = pd.DataFrame({"opportunity_id": ["a", "a", "a", "b", "b", "c", "c"], "y": [1, 1, 0, 0, 0, 0, 0]})

    # a expects 1.6 against 2 (rounds right, misses by 0.4); b expects 1.2 against 0; c expects 1.0 against 0
    result = move_accuracy(data, np.array([0.8, 0.5, 0.3, 0.6, 0.6, 0.5, 0.5]))

    assert result["moves"] == 3
    assert result["exactly right"] == pytest.approx(1 / 3)
    assert result["within one"] == pytest.approx(2 / 3)  # a miss of exactly one counts
    assert result["average miss"] == pytest.approx((0.4 + 1.2 + 1.0) / 3)


def test_team_comparison_counts_attackers_per_move():
    data = pd.DataFrame(
        {
            "team": ["A", "A", "A", "A", "B", "B"],
            "match_id": [1, 1, 2, 2, 3, 3],
            "opportunity_id": ["x", "x", "y", "z", "w", "w"],
            "y": [1, 1, 0, 1, 0, 0],
        }
    )
    y_prob = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    table = team_comparison(data, y_prob, np.random.default_rng(0), draws=200).set_index("team")

    # team A: moves x (2 vs 1.0), y (0 vs 0.5), z (1 vs 0.5)
    assert table.loc["A", "moves"] == 3
    assert table.loc["A", "actual"] == pytest.approx(1.0)
    assert table.loc["A", "expected"] == pytest.approx(2 / 3)
    assert table.loc["A", "difference"] == pytest.approx(1 / 3)
    assert table.loc["A", "note"] == "two matches: unreliable"
    # team B has one match, which can only resample to itself, so it gets no range
    assert table.loc["B", "difference"] == pytest.approx(-1.0)
    assert np.isnan(table.loc["B", "low"]) and np.isnan(table.loc["B", "high"])
    assert table.loc["B", "note"] == "one match: no range"


def test_differences_smaller_than_sampling_noise_are_pulled_all_the_way_to_zero():
    # 22, 20 and 18 of 40 against 20 expected: a spread well inside what chance alone produces
    outcomes = [1] * 22 + [0] * 18 + [1] * 20 + [0] * 20 + [1] * 18 + [0] * 22
    data = pd.DataFrame({"player_id": np.repeat([1, 2, 3], 40), "y": outcomes})

    players, check = player_comparison(data, np.full(120, 0.5), np.random.default_rng(0), simulations=50)

    assert players.set_index("player_id")["raw"].to_dict() == pytest.approx({1: 0.05, 2: 0.0, 3: -0.05})
    assert players["shrunk"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert check["true spread"] == pytest.approx(0.0)


def test_players_with_big_samples_and_big_differences_keep_them():
    outcomes = {1: 1, 2: 0, 3: 1, 4: 0, 5: 0}  # every example of a player ends the same way
    data = pd.DataFrame(
        {"player_id": np.repeat(list(outcomes), 1000), "y": np.repeat(list(outcomes.values()), 1000)}
    )
    small = pd.DataFrame({"player_id": [6] * 29 + [7] * 30, "y": [1] * 59})  # 29 is too few, 30 is enough
    data = pd.concat([data, small])

    players, check = player_comparison(
        data, np.full(len(data), 0.5), np.random.default_rng(0), minimum=30, simulations=50
    )

    assert sorted(players["player_id"]) == [1, 2, 3, 4, 5, 7]
    shrunk = players.set_index("player_id")["shrunk"]
    assert shrunk.drop(7).to_dict() == pytest.approx({1: 0.5, 2: -0.5, 3: 0.5, 4: -0.5, 5: -0.5}, abs=0.01)
    assert 0 < shrunk[7] < 0.5  # same raw difference as player 1, on fewer examples, so pulled in more
    assert check["share as spread out"] == pytest.approx(
        1 / 51
    )  # none of 50 simulations, plus the real season


def test_match_resample_draws_whole_matches():
    data = pd.DataFrame({"match_id": [1, 1, 1, 2, 3, 3], "y": range(6)})

    rows_per_match = data.groupby("match_id").size()
    repeats = 0
    for seed in range(20):
        sample = match_resample(data, np.random.default_rng(seed))
        times_drawn = (sample.groupby("match_id").size() / rows_per_match).dropna()
        assert (times_drawn == times_drawn.round()).all()  # only whole matches
        assert times_drawn.sum() == 3  # as many draws as there are matches
        repeats += (times_drawn > 1).any()

    assert repeats > 0  # drawn with repeats, so some seasons have a match twice


def test_striker_effects_measure_each_change_against_the_reference():
    data, _ = prepare(examples_frame(), opportunities_frame(examples_frame()))

    effects, coefficients = striker_effects(data, resamples=5, rng=np.random.default_rng(0))

    assert effects["situation"].tolist() == list(STRIKER_CHANGES)
    reference = effects.loc[0]
    assert (reference["change (points)"], reference["change low"], reference["change high"]) == pytest.approx(
        (0.0, 0.0, 0.0)
    )
    assert (effects["low"] <= effects["high"]).all()
    running = effects.set_index("situation").loc["running at goal at 4 m/s"]
    assert running["chance"] > effects.loc[0, "chance"]  # the made-up data rewards running at goal
    assert "numeric__speed_toward_goal" in coefficients["input"].tolist()
