"""Expected box arrivals: a logistic regression of whether an attacker is in the box when a crossing
opportunity ends, evaluated by leave-one-match-out cross-validation, then used to compare teams and players
with their expected values. docs/model_plan.md describes the plan this follows.

Run from the project root after tracking_crosses.build; the report is written to reports/model_report.md:
    python -m tracking_crosses.model
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from tracking_crosses.audit import format_percent, markdown_table
from tracking_crosses.load import load_match
from tracking_crosses.paths import PROCESSED_DIR, REPORTS_DIR, match_file
from tracking_crosses.zones import BOX_ZONES, box_zone

# tuples, so a default argument can never be changed by accident
NUMERIC = (
    "depth",
    "lateral",
    "width",
    "speed_toward_goal",
    "speed_toward_ball_side",
    "nearest_defender",
    "defenders_goal_side",
    "carrier_depth",
    "carrier_lateral",
    "carrier_nearest_defender",
)
FLAGS = ("seen", "in_box_at_start")
CATEGORIES = ("position_group", "started", "game_state")
# what each category's other values are compared with in the average-effects table
CATEGORY_REFERENCES = {
    "position_group": "Center Forward",
    "started": "received a pass",
    "game_state": "drawing",
}
# every feature's plain name and definition, in the report's order; all are measured when the ball goes wide
FEATURES = {
    "depth": ("distance from goal line", "meters from the goal line the player is attacking"),
    "carrier_depth": (
        "ball carrier's distance from goal line",
        "the same measure for the player on the ball",
    ),
    "lateral": (
        "distance from the middle",
        (
            "meters laterally from an imaginary line drawn between the middle of the two goals, positive on "
            "the ball's side"
        ),
    ),
    "carrier_lateral": (
        "ball carrier's distance from the middle",
        "the same measure for the player on the ball",
    ),
    "width": ("width", "the same distance from the middle, ignoring which side"),
    "in_box_at_start": (
        "already in the box",
        (
            "whether the player is in one of the nine box zones defined in the "
            "[README](../README.md#definitions)"
        ),
    ),
    "speed_toward_goal": (
        "speed toward goal",
        "meters per second toward the goal line over the previous half-second",
    ),
    "speed_toward_ball_side": (
        "speed toward the ball's side",
        "meters per second laterally over the previous half-second, positive toward the ball's side",
    ),
    "nearest_defender": ("nearest defender", "meters to the closest opponent, goalkeeper included"),
    "carrier_nearest_defender": (
        "ball carrier's nearest defender",
        "the same measure for the player on the ball",
    ),
    "defenders_goal_side": (
        "defenders between him and goal",
        "outfield opponents nearer the center of the goal than the player",
    ),
    "seen": ("on camera", "whether the player's position was seen rather than estimated by SkillCorner"),
    "position_group": ("position", "the player's position group, such as center forward or full back"),
    "started": ("how the ball got wide", "received a pass, dribbled in, throw-in, won the ball, or other"),
    "game_state": ("game state", "whether the attacking team is winning, drawing or losing"),
}
MIN_PLAYER_OBSERVATIONS = 30
ORDINAL_SUFFIXES = {1: "st", 2: "nd", 3: "rd"}
RESAMPLES = 200  # match-level bootstrap resamples, for the confidence intervals on each effect
SIMULATIONS = 1000  # seasons simulated under the null hypothesis, for the heterogeneity test
SEED = 2026

# the worked example: a center forward 25 m out, 2 m to the ball's side, standing still
EXAMPLE_STRIKER = {
    "position_group": "Center Forward",
    "started": "received a pass",
    "game_state": "drawing",
    "seen": 1,
    "depth": 25.0,
    "lateral": 2.0,
    "width": 2.0,
    "speed_toward_goal": 0.0,
    "speed_toward_ball_side": 0.0,
    "nearest_defender": 3.0,
    "defenders_goal_side": 5,
    "carrier_depth": 20.0,
    "carrier_lateral": 27.0,
    "carrier_nearest_defender": 5.0,
    "in_box_at_start": 0,
}
STRIKER_CHANGES = {
    "as described (the baseline)": {},
    "running at goal at 4 m/s": {"speed_toward_goal": 4.0},
    "two more defenders between him and goal": {"defenders_goal_side": 7},
    "two fewer defenders between him and goal": {"defenders_goal_side": 3},
    "ball carrier pressed, nearest defender 1.5 m": {"carrier_nearest_defender": 1.5},
    "ball carrier with space, nearest defender 10 m": {"carrier_nearest_defender": 10.0},
    "35 m out instead of 25": {"depth": 35.0},
    "his team is losing": {"game_state": "losing"},
    "his team is winning": {"game_state": "winning"},
    "ball dribbled out wide instead of passed": {"started": "dribbled in"},
    "off camera": {"seen": 0},
}


def prepare(examples, opportunities):
    """
    Turns the model examples into observations: excludes rows with missing values, and adds the target y (0 or
    1), whether he starts in the box, his width (unsigned distance from the middle) and whether the
    opportunity ended in a cross. Renames the "Midfield" position group "Midfielder".
    :param examples: DataFrame. From features.model_examples (model_examples.csv).
    :param opportunities: DataFrame. From opportunities.find_opportunities (opportunities.csv).
    :return: Tuple. (data, dropped): the observations and how many rows were excluded.
    """
    raw_features = [column for column in (*NUMERIC, *CATEGORIES) if column in examples.columns]
    missing = examples[raw_features + ["in_box_at_end"]].isna().any(axis=1)
    data = examples[~missing].reset_index(drop=True)
    data["y"] = data["in_box_at_end"].astype(bool).astype(int)
    data["in_box_at_start"] = np.isin(box_zone(data["depth"], data["lateral"]), BOX_ZONES).astype(int)
    data["width"] = data["lateral"].abs()
    data["seen"] = data["seen"].astype(int)
    # SkillCorner names this group "Midfield"; the others name the player, so this one should too
    data["position_group"] = data["position_group"].replace({"Midfield": "Midfielder"})
    ended = data["opportunity_id"].map(opportunities.set_index("opportunity_id")["ended"])
    data["cross"] = ended == "passed into the box"
    return data, int(missing.sum())


def logistic(categories=CATEGORIES):
    """
    The model: logistic regression on standardized numeric features, the two flags and one-hot categories.
    :param categories: Tuple or list of strings. The categorical features.
    :return: Pipeline. Unfitted.
    """
    columns = ColumnTransformer(
        [
            ("numeric", StandardScaler(), list(NUMERIC)),
            ("flags", "passthrough", list(FLAGS)),
            ("categories", OneHotEncoder(handle_unknown="ignore"), list(categories)),
        ]
    )
    return make_pipeline(columns, LogisticRegression(max_iter=3000))


def boosted():
    """
    The benchmark: gradient-boosted trees on the same features, to show whether a more flexible model improves
    on the logistic regression.
    :return: Pipeline. Unfitted.
    """
    columns = ColumnTransformer(
        [
            ("numeric", "passthrough", [*NUMERIC, *FLAGS]),
            ("categories", OneHotEncoder(handle_unknown="ignore", sparse_output=False), list(CATEGORIES)),
        ]
    )
    trees = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.05,
        max_leaf_nodes=15,
        min_samples_leaf=40,
        l2_regularization=1.0,
        random_state=0,
    )
    return make_pipeline(columns, trees)


def held_out_predictions(model, data, group_column):
    """
    Leave-one-group-out cross-validation: predicts each group (a match or a team) with a copy of the model
    fitted on all the other groups, so every prediction is out of sample.
    :param model: Pipeline. Unfitted; scikit-learn fits a fresh copy for each group.
    :param data: DataFrame. From prepare.
    :param group_column: String. The column whose values are held out in turn.
    :return: Array. Out-of-sample predicted probabilities, aligned with data.
    """
    predictions = cross_val_predict(
        model, data, data["y"], groups=data[group_column], cv=LeaveOneGroupOut(), method="predict_proba"
    )
    return predictions[:, 1]


def scores(y_true, y_prob):
    """
    Scores predicted probabilities against outcomes. Classification measures use a 0.5 threshold.
    :param y_true: Array. 1 if he was in the box at the end.
    :param y_prob: Array. Predicted probabilities.
    :return: Dictionary. Log loss, Brier score, AUC, accuracy, no-information rate (accuracy of always
             predicting the majority class), balanced accuracy, precision and recall.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob >= 0.5
    return {
        "log loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "Brier": brier_score_loss(y_true, y_prob),
        "AUC": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "no-information rate": 1 - y_true.mean(),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
    }


def ordinal(n):
    """
    Writes a whole number as an ordinal: 1st, 2nd, 3rd, 4th, 11th, 21st and so on.
    :param n: Integer. 1 or more.
    :return: String.
    """
    # 11th, 12th and 13th break the last-digit rule
    suffix = "th" if n % 100 in (11, 12, 13) else ORDINAL_SUFFIXES.get(n % 10, "th")
    return f"{n}{suffix}"


def calibration(y_true, y_prob):
    """
    Calibration: mean predicted probability against observed rate, by decile of predicted probability.
    :param y_true: Array. 1 if he was in the box at the end.
    :param y_prob: Array. Predicted probabilities.
    :return: DataFrame. One row per decile, labeled 1st to 10th: mean predicted probability, observed rate,
             observations.
    """
    df = pd.DataFrame({"y_prob": y_prob, "y": y_true})
    df["decile"] = pd.qcut(df["y_prob"], 10, labels=False) + 1
    table = df.groupby("decile").agg(
        **{"mean predicted probability": ("y_prob", "mean"), "observed rate": ("y", "mean")},
        observations=("y", "size"),
    )
    table.index = [ordinal(n) for n in table.index]
    return table.reset_index(names="decile")


def opportunity_accuracy(data, y_prob):
    """
    How well the expected number of attackers in the box per opportunity (the sum of predicted probabilities)
    matches the observed number.
    :param data: DataFrame. From prepare.
    :param y_prob: Array. Predicted probabilities, aligned with data.
    :return: Dictionary. opportunities, exactly right (rounded expected count), within one, average miss.
    """
    per_opportunity = (
        data.assign(y_prob=y_prob)
        .groupby("opportunity_id")
        .agg(observed=("y", "sum"), expected=("y_prob", "sum"))
    )
    miss = (per_opportunity["observed"] - per_opportunity["expected"]).abs()
    return {
        "opportunities": len(per_opportunity),
        "exactly right": (per_opportunity["expected"].round() == per_opportunity["observed"]).mean(),
        "within one": (miss <= 1).mean(),
        "average miss": miss.mean(),
    }


def match_resample(data, rng):
    """
    One match-level bootstrap resample: as many matches as the data holds, drawn with replacement.
    :param data: DataFrame. From prepare.
    :param rng: numpy Generator.
    :return: DataFrame. The observations of the drawn matches, each match appearing as often as it was drawn.
    """
    matches = data["match_id"].unique()
    drawn = rng.choice(matches, len(matches))
    return pd.concat([data[data["match_id"] == match] for match in drawn], ignore_index=True)


def fit_resampled(data, resamples, rng):
    """
    Match-level bootstrap: refits the model on resamples of the matches, drawn with replacement. Percentiles
    of the refits' results give the 95% confidence intervals on the model's effects.
    :param data: DataFrame. From prepare.
    :param resamples: Integer. How many bootstrap resamples.
    :param rng: numpy Generator.
    :return: List. One fitted model per resample.
    """
    models = []
    for _ in range(resamples):
        sample = match_resample(data, rng)
        model = logistic()
        model.fit(sample, sample["y"])
        models.append(model)
    return models


def striker_effects(model, resampled_models):
    """
    The worked example: the striker's predicted probability of being in the box at the end under each change
    in STRIKER_CHANGES, with a 95% bootstrap confidence interval.
    :param model: Pipeline. The model fitted on all the data.
    :param resampled_models: List. From fit_resampled.
    :return: DataFrame. One row per change: situation, predicted probability, low, high.
    """
    grid = pd.DataFrame([{**EXAMPLE_STRIKER, **change} for change in STRIKER_CHANGES.values()])
    point = model.predict_proba(grid)[:, 1]
    draws = np.array([resampled.predict_proba(grid)[:, 1] for resampled in resampled_models])
    return pd.DataFrame(
        {
            "situation": list(STRIKER_CHANGES),
            "predicted probability": point,
            "low": np.percentile(draws, 2.5, axis=0),
            "high": np.percentile(draws, 97.5, axis=0),
        }
    )


def relocated(data, farther_out=0.0, toward_ball_side=0.0, wider=0.0):
    """
    Moves every attacker and updates what depends on where he stands: his width and whether he is in the box.
    :param data: DataFrame. From prepare.
    :param farther_out: Float. Meters farther from the goal line.
    :param toward_ball_side: Float. Meters toward the ball's side of the pitch.
    :param wider: Float. Meters farther from the middle, on whichever side he is (the ball's side if central).
    :return: DataFrame. A moved copy of data.
    """
    side = np.where(data["lateral"] < 0, -1.0, 1.0)
    moved = data.assign(
        depth=data["depth"] + farther_out,
        lateral=data["lateral"] + toward_ball_side + wider * side,
    )
    moved["width"] = moved["lateral"].abs()
    moved["in_box_at_start"] = np.isin(box_zone(moved["depth"], moved["lateral"]), BOX_ZONES).astype(int)
    return moved


def effect_scenarios(data):
    """
    The counterfactual comparisons behind the average marginal effects: at least one per feature, in the order
    of FEATURES. Location changes move the player (see relocated); each categorical level is compared with the
    reference level in CATEGORY_REFERENCES.
    :param data: DataFrame. From prepare.
    :return: List. (feature, change, before, after) tuples: before and after are copies of data that differ
             only in that feature.
    """

    def plus(column, amount):
        return data.assign(**{column: data[column] + amount})

    scenarios = [
        ("depth", "5 m farther out", data, relocated(data, farther_out=5)),
        ("carrier_depth", "5 m farther out", data, plus("carrier_depth", 5)),
        ("lateral", "5 m toward the ball's side", data, relocated(data, toward_ball_side=5)),
        ("carrier_lateral", "5 m wider", data, plus("carrier_lateral", 5)),
        ("width", "5 m wider, on whichever side he is", data, relocated(data, wider=5)),
        (
            "in_box_at_start",
            "just inside the box rather than just outside",
            data.assign(in_box_at_start=0),
            data.assign(in_box_at_start=1),
        ),
        ("speed_toward_goal", "1 m/s faster", data, plus("speed_toward_goal", 1)),
        ("speed_toward_ball_side", "1 m/s faster", data, plus("speed_toward_ball_side", 1)),
        ("nearest_defender", "1 m more space", data, plus("nearest_defender", 1)),
        ("carrier_nearest_defender", "1 m more space", data, plus("carrier_nearest_defender", 1)),
        ("defenders_goal_side", "one more defender", data, plus("defenders_goal_side", 1)),
        ("seen", "on camera rather than estimated", data.assign(seen=0), data.assign(seen=1)),
    ]
    for category, reference in CATEGORY_REFERENCES.items():
        before = data.assign(**{category: reference})
        for level in sorted(data[category].unique()):
            if level != reference:
                scenarios.append(
                    (category, f"{level} rather than {reference}", before, data.assign(**{category: level}))
                )
    return scenarios


def average_effects(data, model, resampled_models):
    """
    Average marginal effects: for every feature, the mean predicted probability over all observations before
    and after that feature alone changes as described in effect_scenarios, with a 95% bootstrap confidence
    interval for the mean after the change.
    :param data: DataFrame. From prepare.
    :param model: Pipeline. The model fitted on all the data.
    :param resampled_models: List. From fit_resampled.
    :return: DataFrame. One row per comparison: feature (its plain name), change, before, after, low, high.
    """
    rows = []
    for column, change, before, after in effect_scenarios(data):
        draws = [resampled.predict_proba(after)[:, 1].mean() for resampled in resampled_models]
        low, high = np.percentile(draws, [2.5, 97.5])
        rows.append(
            {
                "feature": FEATURES[column][0],
                "change": change,
                "before": model.predict_proba(before)[:, 1].mean(),
                "after": model.predict_proba(after)[:, 1].mean(),
                "low": low,
                "high": high,
            }
        )
    return pd.DataFrame(rows)


def probability_interval(low, high):
    """
    Writes an interval of probabilities as one piece of text: 0.096 and 0.155 become "9.6–15.5%".
    :param low: Float. A fraction.
    :param high: Float. A fraction.
    :return: String.
    """
    return f"{low * 100:.1f}–{high:.1%}"


def striker_for_report(effects):
    """
    The worked example as the report shows it: the predicted probability as a fraction, for the report to show
    as a percentage, and its 95% confidence interval as text.
    :param effects: DataFrame. From striker_effects.
    :return: DataFrame. situation, predicted probability of arriving in the box, 95% confidence interval.
    """
    return pd.DataFrame(
        {
            "situation": effects["situation"],
            "predicted probability of arriving in the box": effects["predicted probability"],
            "95% confidence interval": [
                probability_interval(low, high) for low, high in zip(effects["low"], effects["high"])
            ],
        }
    )


def effects_for_report(effects):
    """
    The average marginal effects as the report shows them: the mean predicted probability before and after, as
    fractions for the report to show as percentages, and the 95% confidence interval of the mean after the
    change as text, such as "10.2–11.3%".
    :param effects: DataFrame. From average_effects.
    :return: DataFrame. feature, change, before, after, 95% confidence interval.
    """
    return pd.DataFrame(
        {
            "feature": effects["feature"],
            "change": effects["change"],
            "before": effects["before"],
            "after": effects["after"],
            "95% confidence interval": [
                probability_interval(low, high) for low, high in zip(effects["low"], effects["high"])
            ],
        }
    )


def players_for_report(players):
    """
    The player table as the report shows it: rates and differences as fractions, for the report to show as
    percentages, and the 95% credible interval of the empirical Bayes estimate as text, such as "-0.8% to
    +4.3%".
    :param players: DataFrame. From player_comparison, joined with player_details.
    :return: DataFrame. player, team, position, observations, observed, expected, observed − expected,
             empirical Bayes estimate, 95% credible interval.
    """
    # every column shown, in order, with its label in the report
    labels = {
        "player": "player",
        "team": "team",
        "position": "position",
        "observations": "observations",
        "observed": "observed",
        "expected": "expected",
        "raw": "observed − expected",
        "shrunk": "empirical Bayes estimate",
    }
    shown = players[list(labels)].rename(columns=labels)
    shown["95% credible interval"] = [
        f"{low:+.1%} to {high:+.1%}" for low, high in zip(players["low"], players["high"])
    ]
    return shown


def team_comparison(data, y_prob):
    """
    Each team's attackers in the box per crossing opportunity, observed against expected, with a 95%
    confidence interval for observed minus expected from statsmodels: a cluster-robust standard error
    (clustered by match, with the small-sample factor k / (k - 1)) and the t distribution on k - 1 degrees of
    freedom, where k is the team's number of matches. A team with one match gets no interval. The predictions
    should be out of sample for the team (leave-one-team-out).
    :param data: DataFrame. From prepare.
    :param y_prob: Array. Predicted probabilities, aligned with data.
    :return: DataFrame. One row per team: matches, opportunities, observed, expected, difference (observed
             minus expected), low, high.
    """
    opportunities = data.assign(y_prob=y_prob).groupby(["team", "match_id", "opportunity_id"])
    opportunities = opportunities.agg(observed=("y", "sum"), expected=("y_prob", "sum")).reset_index()
    opportunities["difference"] = opportunities["observed"] - opportunities["expected"]
    rows = []
    for team, team_opportunities in opportunities.groupby("team"):
        matches = team_opportunities["match_id"].nunique()
        if matches == 1:
            low, high = np.nan, np.nan
        else:
            # the mean difference as a regression on a constant, so statsmodels can cluster its standard error
            fit = sm.OLS(team_opportunities["difference"].to_numpy(), np.ones(len(team_opportunities))).fit(
                cov_type="cluster", cov_kwds={"groups": team_opportunities["match_id"].to_numpy()}, use_t=True
            )
            low, high = fit.conf_int()[0]
        rows.append(
            {
                "team": team,
                "matches": matches,
                "opportunities": len(team_opportunities),
                "observed": team_opportunities["observed"].mean(),
                "expected": team_opportunities["expected"].mean(),
                "difference": team_opportunities["difference"].mean(),
                "low": low,
                "high": high,
            }
        )
    return pd.DataFrame(rows).sort_values("difference", ascending=False).reset_index(drop=True)


def teams_for_report(teams):
    """
    The team table as the report shows it: attackers per opportunity to two decimals, a sign on every observed
    minus expected, and the confidence interval in one column, such as "+0.01 to +0.21".
    :param teams: DataFrame. From team_comparison, plus a "difference without game state" column.
    :return: DataFrame. team, matches, opportunities, observed, expected, observed − expected, 95% confidence
             interval, observed − expected without game state; the numbers as text.
    """
    return pd.DataFrame(
        {
            "team": teams["team"],
            "matches": teams["matches"],
            "opportunities": teams["opportunities"],
            "observed": [f"{value:.2f}" for value in teams["observed"]],
            "expected": [f"{value:.2f}" for value in teams["expected"]],
            "observed − expected": [f"{value:+.2f}" for value in teams["difference"]],
            "95% confidence interval": [
                None if pd.isna(low) else f"{low:+.2f} to {high:+.2f}"
                for low, high in zip(teams["low"], teams["high"])
            ],
            "observed − expected without game state": [
                f"{value:+.2f}" for value in teams["difference without game state"]
            ],
        }
    )


def player_comparison(data, y_prob, rng, minimum=MIN_PLAYER_OBSERVATIONS, simulations=SIMULATIONS):
    """
    Each player's rate of arriving in the box, observed against expected, for players with at least `minimum`
    observations. Observed minus expected (raw) is shrunk toward zero by empirical Bayes, with the
    between-player variance estimated by the method of moments: observed variance minus mean sampling
    variance. A test for heterogeneity between players compares the Pearson chi-square statistic with its
    distribution in seasons simulated under the null hypothesis that every player's probability is the
    model's.
    :param data: DataFrame. From prepare.
    :param y_prob: Array. Predicted probabilities, aligned with data, out of sample for each player's team.
    :param rng: numpy Generator.
    :param minimum: Integer. Fewest observations for a player to be included.
    :param simulations: Integer. Seasons simulated under the null hypothesis.
    :return: Tuple. (players, check): players has one row per player (observations, observed, expected, raw,
             se, shrunk, the empirical Bayes estimate, and its 95% credible interval low and high), sorted by
             shrunk; check holds players, the chi-square statistic, the mean and 95th percentile of the
             simulated statistics, the Monte Carlo p-value (counting the observed season, so it is never zero)
             and the estimated between-player standard deviation.
    """
    df = data.assign(y_prob=y_prob, residual=data["y"] - y_prob, variance=y_prob * (1 - y_prob))
    grouped = df.groupby("player_id")
    players = pd.DataFrame(
        {
            "observations": grouped.size(),
            "observed": grouped["y"].mean(),
            "expected": grouped["y_prob"].mean(),
            "raw": grouped["residual"].mean(),
            "se": np.sqrt(grouped["variance"].sum()) / grouped.size(),
        }
    )
    players = players[players["observations"] >= minimum]
    true_variance = max(0.0, players["raw"].var() - (players["se"] ** 2).mean())
    weight = true_variance / (true_variance + players["se"] ** 2)
    players["shrunk"] = players["raw"] * weight
    shrunk_se = np.sqrt(weight) * players["se"]
    players["low"] = players["shrunk"] - 1.96 * shrunk_se
    players["high"] = players["shrunk"] + 1.96 * shrunk_se

    # Pearson chi-square: each player's observed minus expected in his own standard errors, squared and summed
    observed = ((players["raw"] / players["se"]) ** 2).sum()
    kept = df[df["player_id"].isin(players.index)]
    codes = pd.factorize(kept["player_id"])[0]
    counts = np.bincount(codes)
    standard_errors = np.sqrt(np.bincount(codes, weights=kept["variance"])) / counts
    probabilities = kept["y_prob"].to_numpy()
    simulated = np.empty(simulations)
    for i in range(simulations):
        outcomes = (rng.random(len(probabilities)) < probabilities).astype(float)
        residuals = np.bincount(codes, weights=outcomes - probabilities) / counts
        simulated[i] = ((residuals / standard_errors) ** 2).sum()
    # plain floats, so the report can format them and type checkers know they are single numbers
    check = {
        "players": len(players),
        "chi-square": float(observed),
        "simulated mean": float(simulated.mean()),
        "simulated 95th percentile": float(np.percentile(simulated, 95)),
        # the observed season counts as one draw, so a finite simulation never gives a p-value of zero
        "p-value": float(((simulated >= observed).sum() + 1) / (simulations + 1)),
        "between-player sd": float(np.sqrt(true_variance)),
    }
    players = players.sort_values("shrunk", ascending=False).reset_index()
    return players, check


def position_scores(data, y_prob):
    """
    Discrimination within each position group: log loss and AUC. Mean predicted probability and observed rate
    are left out because position is a feature, so they match by construction.
    :param data: DataFrame. From prepare.
    :param y_prob: Array. Predicted probabilities, aligned with data.
    :return: DataFrame. One row per position group.
    """
    rows = []
    for position, group in data.assign(y_prob=y_prob).groupby("position_group"):
        rows.append(
            {
                "position": position,
                "observations": len(group),
                "log loss": log_loss(group["y"], group["y_prob"], labels=[0, 1]),
                "AUC": roc_auc_score(group["y"], group["y_prob"]),
            }
        )
    return pd.DataFrame(rows)


def player_details(data):
    """
    Names, teams and usual positions for the players in the data, from the match files.
    :param data: DataFrame. From prepare.
    :return: DataFrame. Indexed by player_id: player, team (two teams joined with "/"), position.
    """
    names = {}
    for match_id in data["match_id"].unique():
        players = load_match(match_file(match_id, "match.json"))["players"]
        names.update(zip(players["player_id"], players["name"]))
    grouped = data.groupby("player_id")
    return pd.DataFrame(
        {
            "player": grouped.size().index.map(names),
            "team": grouped["team"].agg(lambda teams: "/".join(sorted(teams.unique()))),
            "position": grouped["position_group"].agg(lambda positions: positions.mode()[0]),
        },
        index=grouped.size().index,
    )


def match_date(match_id):
    """
    When a match was played.
    :param match_id: Integer. A downloaded SkillCorner match id.
    :return: String. The match file's date_time, which sorts in time order.
    """
    with open(match_file(match_id, "match.json"), encoding="utf-8") as f:
        return json.load(f)["date_time"]


def build_report():
    """
    Runs everything in docs/model_plan.md on the built tables.
    :return: String. The report as Markdown.
    """
    rng = np.random.default_rng(SEED)
    examples = pd.read_csv(PROCESSED_DIR / "model_examples.csv")
    opportunities = pd.read_csv(PROCESSED_DIR / "opportunities.csv")
    data, dropped = prepare(examples, opportunities)

    by_match = held_out_predictions(logistic(), data, "match_id")
    by_team = held_out_predictions(logistic(), data, "team")
    baseline = np.zeros(len(data))
    for match_id in data["match_id"].unique():
        held = (data["match_id"] == match_id).to_numpy()
        baseline[held] = data.loc[~held, "y"].mean()
    without_state = held_out_predictions(logistic(["position_group", "started"]), data, "match_id")
    benchmark = held_out_predictions(boosted(), data, "match_id")
    testing = pd.DataFrame(
        {
            "base rate<sup>1</sup>": scores(data["y"], baseline),
            "logistic regression (the model)": scores(data["y"], by_match),
            "the model without game state<sup>2</sup>": scores(data["y"], without_state),
            "boosted trees (benchmark)": scores(data["y"], benchmark),
        }
    ).T.reset_index(names="model")
    # a constant prediction within each match ranks nobody, so its AUC is undefined
    testing.loc[testing["model"] == "base rate<sup>1</sup>", "AUC"] = np.nan

    last_four = sorted(data["match_id"].unique(), key=match_date)[-4:]
    late = data["match_id"].isin(last_four).to_numpy()
    early_model = logistic()
    early_model.fit(data[~late], data.loc[~late, "y"])
    by_date = early_model.predict_proba(data[late])[:, 1]
    seen = data[data["seen"] == 1].reset_index(drop=True)
    crosses = data[data["cross"]].reset_index(drop=True)
    near = (data["depth"] < 30).to_numpy()
    checks = pd.DataFrame(
        {
            "temporal holdout: last 4 matches, trained on the first 16": scores(data.loc[late, "y"], by_date),
            "same 4 matches, leave-one-match-out": scores(data.loc[late, "y"], by_match[late]),
            "leave-one-team-out cross-validation": scores(data["y"], by_team),
            "players seen on camera only": scores(
                seen["y"], held_out_predictions(logistic(), seen, "match_id")
            ),
            "opportunities that end in a cross only": scores(
                crosses["y"], held_out_predictions(logistic(), crosses, "match_id")
            ),
            "players within 30 m at the start and seen on camera": scores(
                data.loc[near & (data["seen"] == 1).to_numpy(), "y"],
                by_match[near & (data["seen"] == 1).to_numpy()],
            ),
            "players within 30 m at the start and position estimated": scores(
                data.loc[near & (data["seen"] == 0).to_numpy(), "y"],
                by_match[near & (data["seen"] == 0).to_numpy()],
            ),
        }
    ).T.reset_index(names="check")

    model = logistic()
    model.fit(data, data["y"])
    resampled_models = fit_resampled(data, RESAMPLES, rng)
    effects = striker_effects(model, resampled_models)
    feature_effects = average_effects(data, model, resampled_models)
    teams = team_comparison(data, by_team)
    teams_without_state = team_comparison(
        data, held_out_predictions(logistic(["position_group", "started"]), data, "team")
    )
    teams["difference without game state"] = teams["team"].map(
        teams_without_state.set_index("team")["difference"]
    )
    players, check = player_comparison(data, by_team, rng)
    players = players.join(player_details(data), on="player_id")
    accuracy = opportunity_accuracy(data, by_match)

    percent = ["accuracy", "no-information rate", "balanced accuracy", "precision", "recall"]
    columns = [
        "log loss",
        "AUC",
        "accuracy",
        "no-information rate",
        "balanced accuracy",
        "precision",
        "recall",
    ]
    parts = [
        "# Expected arrivals into the box: model report",
        (
            "Generated by `python -m tracking_crosses.model`, following "
            "[`docs/model_plan.md`](../docs/model_plan.md)."
        ),
        (
            "Conclusions are in the README's [What I found](../README.md#what-i-found) and "
            "[Limitations](../README.md#limitations) sections."
        ),
        "## Data",
        (
            f"Comprises {data['match_id'].nunique()} matches involving {data['team'].nunique()} teams in "
            f"the 2024/25 A-League season. The model covers {len(data):,} observations, each an attacking "
            "player within 45 m of the goal line when a crossing opportunity began. "
            f"{dropped} observations ({format_percent(dropped / (len(data) + dropped))}) were excluded "
            f"for missing values. In {data['y'].sum():,} observations ({format_percent(data['y'].mean())}), "
            "the attacker was in the box when the opportunity ended."
        ),
        (
            "Crossing opportunities, the crossing area and the box zones are defined in the "
            "[README](../README.md#definitions)."
        ),
        "## Features",
        "Everything the model knows about each attacker, measured when the crossing opportunity begins.",
        markdown_table(pd.DataFrame(list(FEATURES.values()), columns=["feature", "definition"])),
        "## Testing: leave-one-match-out cross-validation",
        markdown_table(testing[["model"] + columns], percent_columns=percent),
        (
            # two trailing spaces end a Markdown line without starting a new paragraph
            "1: the base rate gives every observation the same predicted probability: the share of "
            "observations in the box in the other matches  \n"
            "2: game state was added after I designed the model in order to see if it would be helpful "
            "and is therefore reported here"
        ),
        (
            "## Calibration: mean predicted probability against observed rate, by decile of predicted "
            "probability"
        ),
        markdown_table(
            calibration(data["y"], by_match), percent_columns=["mean predicted probability", "observed rate"]
        ),
        (
            "Per opportunity, the predicted number of attackers in the box (the sum of predicted "
            "probabilities, rounded) is exactly right in "
            f"{format_percent(accuracy['exactly right'])} of {accuracy['opportunities']:,} opportunities "
            f"and within one in {format_percent(accuracy['within one'])}; the average miss is "
            f"{accuracy['average miss']:.2f} attackers."
        ),
        "## Additional model checks",
        markdown_table(checks[["check"] + columns], percent_columns=percent),
        "### By position",
        markdown_table(position_scores(data, by_match)),
        "## What changes an attacker's predicted probability",
        "### The baseline striker",
        (
            "A center forward 25 m from the goal line, 2 m to the ball's side, standing still, with five "
            "defenders between him and the goal; the ball has been passed to a teammate out wide, whose "
            "nearest defender is 5 m away, and the score is level. 95% confidence intervals come from a "
            f"match-level bootstrap: the model is refitted on {RESAMPLES} resamples of the "
            f"{data['match_id'].nunique()} matches, drawn with replacement."
        ),
        "### How varying features affect his predicted probability of arriving in the box",
        markdown_table(
            striker_for_report(effects), percent_columns=["predicted probability of arriving in the box"]
        ),
        "## Average marginal effects",
        (
            "For each feature, the mean predicted probability of arriving in the box across all "
            f"{len(data):,} observations, before and after that feature alone is changed as shown, with "
            "all other features held fixed. Changing a player's location also updates his width and "
            "whether he is in the box. Categorical features are compared with the reference level named "
            "in the change column. The 95% confidence interval is for the mean after the change, from "
            f"the same {RESAMPLES} bootstrap resamples as the worked example."
        ),
        markdown_table(effects_for_report(feature_effects), percent_columns=["before", "after"]),
        "## Teams: attackers in the box per opportunity, observed against expected",
        (
            "Expected values come from leave-one-team-out predictions: each team is predicted by a model "
            "trained on the other twelve. 95% confidence intervals for observed − expected use "
            "cluster-robust standard errors, clustered by match, with the t distribution on k − 1 degrees "
            "of freedom, where k is the team's number of matches; they widen sharply for teams with few "
            "matches, and a team with one match has none. Game state is confounded with team (some teams "
            "were losing for most of their matches), so observed − expected without game state is also "
            "shown."
        ),
        markdown_table(teams_for_report(teams)),
        "## Players: rate of arriving in the box, observed against expected",
        (
            f"{check['players']} players with at least {MIN_PLAYER_OBSERVATIONS} observations, each "
            "predicted by leave-one-team-out (a model trained without his team). Observed − expected is "
            "shrunk toward zero by empirical Bayes, with the between-player variance estimated by the "
            "method of moments (observed variance minus mean sampling variance); the estimated "
            f"between-player standard deviation (τ) is {check['between-player sd'] * 100:.1f} percentage "
            "points. A test for heterogeneity between players (Pearson chi-square "
            f"{check['chi-square']:.1f}, against a mean of {check['simulated mean']:.1f} under the null "
            "hypothesis that players do not differ) gives a Monte Carlo p-value of "
            f"{check['p-value']:.3f}, from {SIMULATIONS:,} seasons simulated under the null plus the "
            "observed one. No player's 95% credible interval excludes zero. The by-position repeat in the "
            "plan is left out: position is a feature, so the model matches each position's average by "
            "construction."
        ),
        markdown_table(
            players_for_report(players),
            percent_columns=["observed", "expected", "observed − expected", "empirical Bayes estimate"],
        ),
    ]
    return "\n\n".join(parts) + "\n"


def main():
    report = build_report()
    REPORTS_DIR.mkdir(exist_ok=True)
    path = REPORTS_DIR / "model_report.md"
    path.write_text(report, encoding="utf-8")
    print(path)


if __name__ == "__main__":
    main()
