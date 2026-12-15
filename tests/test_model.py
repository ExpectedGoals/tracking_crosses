import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, ClassifierMixin

from tracking_crosses.model import (
    CATEGORIES,
    FEATURES,
    FLAGS,
    NUMERIC,
    STRIKER_CHANGES,
    average_effects,
    effect_scenarios,
    effects_for_report,
    fit_resampled,
    held_out_predictions,
    logistic,
    match_resample,
    opportunity_accuracy,
    ordinal,
    player_comparison,
    players_for_report,
    position_scores,
    prepare,
    probability_interval,
    relocated,
    scores,
    striker_effects,
    striker_for_report,
    team_comparison,
    teams_for_report,
)


def examples_frame(matches=4, per_match=80, seed=0):
    """Synthetic model examples with a known effect: being closer to goal and running at it raise the
    probability."""
    rng = np.random.default_rng(seed)
    n = matches * per_match
    depth = rng.uniform(2, 45, n)
    speed = rng.normal(1, 2, n)
    probability = 1 / (1 + np.exp(-(2.5 - 0.15 * depth + 0.6 * speed)))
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
            "in_box_at_end": rng.random(n) < probability,
        }
    )


def opportunities_frame(examples):
    ids = examples["opportunity_id"].unique()
    return pd.DataFrame(
        {"opportunity_id": ids, "ended": ["passed into the box" if i.endswith("_0") else "lost" for i in ids]}
    )


def test_prepare_drops_missing_features_and_adds_the_target_and_flags():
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
    assert "Midfielder" in set(data["position_group"]) and "Midfield" not in set(data["position_group"])
    assert data.loc[data["opportunity_id"] == "0_0", "cross"].all()
    assert not data.loc[data["opportunity_id"] == "0_1", "cross"].any()


FITTED_ON = []  # the matches each RecordingModel was trained on, in order


class RecordingModel(ClassifierMixin, BaseEstimator):
    """Predicts the training data's average and records which matches it was trained on."""

    def fit(self, data, y):
        FITTED_ON.append(set(data["match_id"]))
        self.classes_ = np.array([0, 1])
        self.rate = np.mean(y)
        return self

    def predict_proba(self, data):
        return np.column_stack([np.full(len(data), 1 - self.rate), np.full(len(data), self.rate)])

    def predict(self, data):
        return (self.predict_proba(data)[:, 1] >= 0.5).astype(int)


def test_held_out_predictions_never_come_from_a_model_that_saw_the_group():
    data = pd.DataFrame({"match_id": [1, 1, 2, 2, 3], "y": [1, 1, 0, 0, 0]})
    FITTED_ON.clear()

    predictions = held_out_predictions(RecordingModel(), data, "match_id")

    assert FITTED_ON == [{2, 3}, {1, 3}, {1, 2}]
    assert predictions.tolist() == pytest.approx([0.0, 0.0, 2 / 3, 2 / 3, 0.5])


def test_scores_include_the_no_information_rate():
    result = scores([0, 0, 0, 1], [0.1, 0.2, 0.6, 0.9])

    assert result["accuracy"] == pytest.approx(0.75)
    assert result["no-information rate"] == pytest.approx(0.75)
    assert result["precision"] == pytest.approx(0.5)
    assert result["recall"] == pytest.approx(1.0)
    assert result["balanced accuracy"] == pytest.approx((2 / 3 + 1) / 2)
    assert result["AUC"] == pytest.approx(1.0)


def test_opportunity_accuracy_adds_up_the_probabilities_in_each_opportunity():
    data = pd.DataFrame({"opportunity_id": ["a", "a", "a", "b", "b", "c", "c"], "y": [1, 1, 0, 0, 0, 0, 0]})

    # a expects 1.6 against 2 (rounds right, misses by 0.4); b expects 1.2 against 0; c expects 1.0 against 0
    result = opportunity_accuracy(data, np.array([0.8, 0.5, 0.3, 0.6, 0.6, 0.5, 0.5]))

    assert result["opportunities"] == 3
    assert result["exactly right"] == pytest.approx(1 / 3)
    assert result["within one"] == pytest.approx(2 / 3)  # a miss of exactly one counts
    assert result["average miss"] == pytest.approx((0.4 + 1.2 + 1.0) / 3)


def test_team_comparison_counts_attackers_per_opportunity_with_a_small_sample_interval():
    data = pd.DataFrame(
        {
            "team": ["A", "A", "A", "A", "B", "B"],
            "match_id": [1, 1, 2, 2, 3, 3],
            "opportunity_id": ["x", "x", "y", "z", "w", "w"],
            "y": [1, 1, 0, 1, 0, 0],
        }
    )
    y_prob = np.array([0.5, 0.5, 0.5, 0.5, 0.5, 0.5])

    table = team_comparison(data, y_prob).set_index("team")

    # team A: opportunities x (2 vs 1.0), y (0 vs 0.5), z (1 vs 0.5); match 1 is +1, match 2 is 0
    assert table.loc["A", "opportunities"] == 3
    assert table.loc["A", "observed"] == pytest.approx(1.0)
    assert table.loc["A", "expected"] == pytest.approx(2 / 3)
    assert table.loc["A", "difference"] == pytest.approx(1 / 3)
    # standard error: matches sit +2/3 and -2/3 from what 1/3 per opportunity predicts, so
    # sqrt(2 / 1 * 8/9) / 3 = 4/9; with two matches the t value is 12.706
    margin = 12.706204736 * 4 / 9
    assert (table.loc["A", "low"], table.loc["A", "high"]) == pytest.approx((1 / 3 - margin, 1 / 3 + margin))
    # team B has one match, so there is no interval
    assert table.loc["B", "difference"] == pytest.approx(-1.0)
    assert np.isnan(table.loc["B", "low"]) and np.isnan(table.loc["B", "high"])


def test_teams_for_report_uses_two_decimals_and_signs_the_differences():
    teams = pd.DataFrame(
        {
            "team": ["A", "B"],
            "matches": [7, 1],
            "opportunities": [359, 23],
            "observed": [1.1950, 0.957],
            "expected": [1.0862, 1.003],
            "difference": [0.1088, -0.046],
            "low": [0.0123, np.nan],
            "high": [0.2054, np.nan],
            "difference without game state": [0.0625, -0.0525],
        }
    )

    shown = teams_for_report(teams)

    assert shown.loc[
        0, ["observed", "expected", "observed − expected", "95% confidence interval"]
    ].tolist() == [
        "1.20",
        "1.09",
        "+0.11",
        "+0.01 to +0.21",
    ]
    assert shown.loc[0, "observed − expected without game state"] == "+0.06"
    assert pd.isna(shown.loc[1, "95% confidence interval"]) and shown.loc[1, "observed − expected"] == "-0.05"


def test_differences_smaller_than_sampling_noise_are_pulled_all_the_way_to_zero():
    # 22, 20 and 18 of 40 against 20 expected: less variance between players than sampling alone produces
    outcomes = [1] * 22 + [0] * 18 + [1] * 20 + [0] * 20 + [1] * 18 + [0] * 22
    data = pd.DataFrame({"player_id": np.repeat([1, 2, 3], 40), "y": outcomes})

    players, check = player_comparison(data, np.full(120, 0.5), np.random.default_rng(0), simulations=50)

    assert players.set_index("player_id")["raw"].to_dict() == pytest.approx({1: 0.05, 2: 0.0, 3: -0.05})
    assert players["shrunk"].tolist() == pytest.approx([0.0, 0.0, 0.0])
    assert check["between-player sd"] == pytest.approx(0.0)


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
    assert check["p-value"] == pytest.approx(1 / 51)  # none of 50 simulations, plus the real season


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

    assert repeats > 0  # drawn with replacement, so some resamples contain a match twice


def test_striker_effects_give_each_situation_a_probability_and_an_interval():
    data, _ = prepare(examples_frame(), opportunities_frame(examples_frame()))

    model = logistic().fit(data, data["y"])

    effects = striker_effects(model, fit_resampled(data, 5, np.random.default_rng(0)))

    assert effects["situation"].tolist() == list(STRIKER_CHANGES)
    assert list(effects.columns) == ["situation", "predicted probability", "low", "high"]
    assert (effects["low"] <= effects["high"]).all()
    running = effects.set_index("situation").loc["running at goal at 4 m/s"]
    assert (
        running["predicted probability"] > effects.loc[0, "predicted probability"]
    )  # the synthetic data rewards running


def test_every_feature_has_a_plain_name_and_definition():
    assert set(FEATURES) == {*NUMERIC, *FLAGS, *CATEGORIES}


def test_ordinal():
    numbers = [1, 2, 3, 4, 10, 11, 12, 13, 21, 22, 23, 101, 111, 112]

    assert [ordinal(n) for n in numbers] == [
        "1st",
        "2nd",
        "3rd",
        "4th",
        "10th",
        "11th",
        "12th",
        "13th",
        "21st",
        "22nd",
        "23rd",
        "101st",
        "111th",
        "112th",
    ]


def test_relocated_moves_the_player_and_updates_what_depends_on_where_he_is():
    data = pd.DataFrame(
        {"depth": [15.0, 30.0], "lateral": [0.0, -12.0]}
    )  # in the Inside Edge; far side, outside

    farther = relocated(data, farther_out=5)
    wider = relocated(data, wider=5)
    toward = relocated(data, toward_ball_side=5)

    assert farther["depth"].tolist() == [20.0, 35.0]
    assert farther["in_box_at_start"].tolist() == [0, 0]  # 20 m out is beyond the 18-yard line
    assert wider["lateral"].tolist() == [5.0, -17.0]  # wider on whichever side he is; central counts as near
    assert wider["width"].tolist() == [5.0, 17.0]
    assert toward["lateral"].tolist() == [5.0, -7.0]
    assert toward["width"].tolist() == [5.0, 7.0]
    assert data["depth"].tolist() == [15.0, 30.0]  # the original is left alone


def test_every_feature_has_an_effect_and_each_scenario_changes_only_its_feature():
    data, _ = prepare(examples_frame(), opportunities_frame(examples_frame()))
    location = {"depth", "lateral", "width", "in_box_at_start"}  # these move together when a player moves

    scenarios = effect_scenarios(data)

    assert [column for column in FEATURES if column in {s[0] for s in scenarios}] == list(FEATURES)
    for column, change, before, after in scenarios:
        changed = {name for name in before.columns if not before[name].equals(after[name])}
        allowed = location if column in location else {column}
        assert changed and changed <= allowed, (column, change, changed)
    categories = [(s[0], s[1]) for s in scenarios if s[0] == "game_state"]
    assert categories == [
        ("game_state", "losing rather than drawing"),
        ("game_state", "winning rather than drawing"),
    ]


def test_average_effects_find_the_planted_effect_of_running_at_goal():
    data, _ = prepare(examples_frame(), opportunities_frame(examples_frame()))
    model = logistic().fit(data, data["y"])

    effects = average_effects(data, model, fit_resampled(data, 5, np.random.default_rng(0)))

    running = effects[effects["feature"] == "speed toward goal"].iloc[0]
    assert running["change"] == "1 m/s faster"
    assert running["after"] > running["before"]  # the synthetic data rewards running at goal
    farther = effects[effects["feature"] == "distance from goal line"].iloc[0]
    assert farther["after"] < farther["before"]  # and being closer to goal
    assert (effects["low"] <= effects["high"]).all()


def test_position_scores():
    data = pd.DataFrame({"position_group": ["A", "A", "A", "A", "B", "B"], "y": [1, 0, 0, 1, 0, 1]})

    table = position_scores(data, np.array([0.9, 0.2, 0.1, 0.6, 0.3, 0.7])).set_index("position")

    assert table.loc["A", "observations"] == 4
    assert table.loc["A", "AUC"] == pytest.approx(1.0)
    assert list(table.columns) == ["observations", "log loss", "AUC"]


def test_effects_for_report_shows_before_after_and_the_confidence_interval():
    effects = pd.DataFrame(
        {
            "feature": ["distance from goal line"],
            "change": ["5 m farther out"],
            "before": [0.1769],
            "after": [0.1063],
            "low": [0.1021],
            "high": [0.1134],
        }
    )

    row = effects_for_report(effects).iloc[0]

    assert (row["before"], row["after"]) == pytest.approx((0.1769, 0.1063))
    assert row["95% confidence interval"] == "10.2–11.3%"


def test_intervals_are_written_as_one_column():
    assert probability_interval(0.096, 0.155) == "9.6–15.5%"
    striker = pd.DataFrame(
        {"situation": ["baseline"], "predicted probability": [0.123], "low": [0.096], "high": [0.155]}
    )
    assert striker_for_report(striker).loc[0, "95% confidence interval"] == "9.6–15.5%"
    players = pd.DataFrame(
        {
            "player": ["L. Rogerson"],
            "team": ["Auckland FC"],
            "position": ["Wide Attacker"],
            "observations": [234],
            "observed": [0.312],
            "expected": [0.262],
            "raw": [0.050],
            "shrunk": [0.017],
            "low": [-0.008],
            "high": [0.043],
        }
    )
    shown = players_for_report(players)
    assert shown.loc[0, "95% credible interval"] == "-0.8% to +4.3%"
    assert list(shown.columns) == [
        "player",
        "team",
        "position",
        "observations",
        "observed",
        "expected",
        "observed − expected",
        "empirical Bayes estimate",
        "95% credible interval",
    ]
