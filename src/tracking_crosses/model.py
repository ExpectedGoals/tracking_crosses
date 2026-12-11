"""Expected box arrivals: a model of which attackers reach the box during a crossing opportunity, tested on matches
it never saw, then used to compare teams and players with what their situations predict. docs/model_plan.md
describes the plan this follows.

Run from the project root after tracking_crosses.build; the report is written to reports/model_report.md:
    python -m tracking_crosses.model
"""

import json

import numpy as np
import pandas as pd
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
MIN_PLAYER_EXAMPLES = 30
RESAMPLES = 200  # model refits on resampled matches, for the ranges on each effect
SIMULATIONS = 1000  # seasons simulated from the model's chances
SEED = 2026

# the example striker whose chances show what each input does: 25 m out, 2 m to the ball's side, standing still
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
    "as described (the reference)": {},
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
    Turns the model examples into the model's data: drops examples with a missing input or target and adds the
    target as 0 or 1, whether he starts in the box, how far he is from the middle on either side, and whether the
    move ended in a cross.
    :param examples: DataFrame. From features.model_examples (model_examples.csv).
    :param opportunities: DataFrame. From opportunities.find_opportunities (opportunities.csv).
    :return: Tuple. (data, dropped): the DataFrame and how many examples were dropped.
    """
    raw_inputs = [column for column in (*NUMERIC, *CATEGORIES) if column in examples.columns]
    missing = examples[raw_inputs + ["in_box_at_end"]].isna().any(axis=1)
    data = examples[~missing].reset_index(drop=True)
    data["y"] = data["in_box_at_end"].astype(bool).astype(int)
    data["in_box_at_start"] = np.isin(box_zone(data["depth"], data["lateral"]), BOX_ZONES).astype(int)
    data["width"] = data["lateral"].abs()
    data["seen"] = data["seen"].astype(int)
    ended = data["opportunity_id"].map(opportunities.set_index("opportunity_id")["ended"])
    data["cross"] = ended == "passed into the box"
    return data, int(missing.sum())


def logistic(categories=CATEGORIES):
    """
    The model: logistic regression on standardized numeric inputs, the two flags and one-hot categories.
    :param categories: Tuple or list of strings. The categorical inputs.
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
    The benchmark: boosted trees on the same inputs, to show whether a more flexible method finds more.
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


def held_out_predictions(make_model, data, group_column):
    """
    Predicts each group (a match or a team) with a model fitted on every other group, so no prediction comes from a
    model that saw that group.
    :param make_model: Function. Returns an unfitted model with fit and predict_proba.
    :param data: DataFrame. From prepare.
    :param group_column: String. The column whose values are held out in turn.
    :return: Array. The predicted chance of being in the box, aligned with data.
    """
    predictions = np.zeros(len(data))
    for group in data[group_column].unique():
        held = (data[group_column] == group).to_numpy()
        model = make_model()
        model.fit(data[~held], data.loc[~held, "y"])
        predictions[held] = model.predict_proba(data[held])[:, 1]
    return predictions


def scores(y_true, y_prob):
    """
    How well predicted chances match what happened. A chance of 50% or more counts as a "yes" for the measures
    that need one.
    :param y_true: Array. 1 if he was in the box at the end.
    :param y_prob: Array. The predicted chances.
    :return: Dictionary. Log loss, Brier score, AUC, accuracy, the accuracy of always predicting "no", balanced
             accuracy, precision and recall.
    """
    y_true = np.asarray(y_true)
    y_prob = np.asarray(y_prob)
    y_pred = y_prob >= 0.5
    return {
        "log loss": log_loss(y_true, y_prob, labels=[0, 1]),
        "Brier": brier_score_loss(y_true, y_prob),
        "AUC": roc_auc_score(y_true, y_prob),
        "accuracy": accuracy_score(y_true, y_pred),
        "always no": 1 - y_true.mean(),
        "balanced accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred),
    }


def calibration(y_true, y_prob):
    """
    Predicted against actual, in tenths of the predicted chance.
    :param y_true: Array. 1 if he was in the box at the end.
    :param y_prob: Array. The predicted chances.
    :return: DataFrame. One row per tenth: predicted, actual, examples.
    """
    df = pd.DataFrame({"y_prob": y_prob, "y": y_true})
    df["tenth"] = pd.qcut(df["y_prob"], 10, labels=False) + 1
    table = df.groupby("tenth").agg(
        predicted=("y_prob", "mean"), actual=("y", "mean"), examples=("y", "size")
    )
    return table.reset_index()


def move_accuracy(data, y_prob):
    """
    How well the predicted number of attackers in the box (the sum of the chances in a move) matches the actual
    number.
    :param data: DataFrame. From prepare.
    :param y_prob: Array. The predicted chances, aligned with data.
    :return: Dictionary. moves, exactly right (rounded prediction), within one, average miss.
    """
    moves = (
        data.assign(y_prob=y_prob)
        .groupby("opportunity_id")
        .agg(actual=("y", "sum"), expected=("y_prob", "sum"))
    )
    miss = (moves["actual"] - moves["expected"]).abs()
    return {
        "moves": len(moves),
        "exactly right": (moves["expected"].round() == moves["actual"]).mean(),
        "within one": (miss <= 1).mean(),
        "average miss": miss.mean(),
    }


def match_resample(data, rng):
    """
    A pretend season: as many matches as the data holds, drawn at random with repeats.
    :param data: DataFrame. From prepare.
    :param rng: numpy Generator.
    :return: DataFrame. The examples of the drawn matches, a match appearing as often as it was drawn.
    """
    matches = data["match_id"].unique()
    drawn = rng.choice(matches, len(matches))
    return pd.concat([data[data["match_id"] == match] for match in drawn], ignore_index=True)


def striker_effects(data, resamples, rng):
    """
    The example striker's chance of being in the box at the end under each change in STRIKER_CHANGES, with 95%
    ranges from refitting the model on resampled matches. Changes are in percentage points.
    :param data: DataFrame. From prepare.
    :param resamples: Integer. How many refits.
    :param rng: numpy Generator.
    :return: Tuple. (effects, coefficients): effects has one row per change (chance, its range, the change from the
             reference and its range); coefficients has the fitted coefficients with their ranges.
    """
    grid = pd.DataFrame([{**EXAMPLE_STRIKER, **change} for change in STRIKER_CHANGES.values()])
    model = logistic()
    model.fit(data, data["y"])
    point = model.predict_proba(grid)[:, 1]
    names = model[0].get_feature_names_out()
    draws = []
    coefficient_draws = []
    for _ in range(resamples):
        sample = match_resample(data, rng)
        refit = logistic()
        refit.fit(sample, sample["y"])
        draws.append(refit.predict_proba(grid)[:, 1])
        coefficient_draws.append(pd.Series(refit[-1].coef_[0], index=refit[0].get_feature_names_out()))
    draws = np.array(draws)
    changes = draws - draws[:, [0]]
    effects = pd.DataFrame(
        {
            "situation": list(STRIKER_CHANGES),
            "chance": point,
            "low": np.percentile(draws, 2.5, axis=0),
            "high": np.percentile(draws, 97.5, axis=0),
            "change (points)": point - point[0],
            "change low": np.percentile(changes, 2.5, axis=0),
            "change high": np.percentile(changes, 97.5, axis=0),
        }
    )
    drawn = pd.DataFrame(coefficient_draws)
    coefficients = pd.DataFrame(
        {
            "coefficient": pd.Series(model[-1].coef_[0], index=names),
            "low": drawn.quantile(0.025),
            "high": drawn.quantile(0.975),
        }
    )
    return effects, coefficients.sort_values("coefficient").reset_index(names="input")


def team_comparison(data, y_prob, rng, draws=4000):
    """
    Each team's attackers in the box per move, actual against expected, with a 95% range from resampling the team's
    own matches. A team with one match gets no range, and teams with one or two matches carry a note. The
    predictions should come from models that never saw the team.
    :param data: DataFrame. From prepare.
    :param y_prob: Array. Predicted chances, aligned with data.
    :param rng: numpy Generator.
    :param draws: Integer. Resamples per team.
    :return: DataFrame. One row per team: matches, moves, actual, expected, difference, low, high, note.
    """
    moves = data.assign(y_prob=y_prob).groupby(["team", "match_id", "opportunity_id"])
    moves = moves.agg(actual=("y", "sum"), expected=("y_prob", "sum")).reset_index()
    rows = []
    for team, team_moves in moves.groupby("team"):
        per_match = team_moves.groupby("match_id").agg(
            actual=("actual", "sum"), expected=("expected", "sum"), moves=("actual", "size")
        )
        if len(per_match) == 1:
            # one match only ever resamples to itself, so a range would look certain while saying nothing
            low, high = np.nan, np.nan
        else:
            picks = rng.integers(0, len(per_match), (draws, len(per_match)))
            actual, expected, count = (
                per_match[column].to_numpy()[picks].sum(axis=1) for column in per_match
            )
            low, high = np.percentile((actual - expected) / count, [2.5, 97.5])
        note = {1: "one match: no range", 2: "two matches: unreliable"}.get(len(per_match), "")
        rows.append(
            {
                "team": team,
                "matches": len(per_match),
                "moves": len(team_moves),
                "actual": team_moves["actual"].mean(),
                "expected": team_moves["expected"].mean(),
                "difference": team_moves["actual"].mean() - team_moves["expected"].mean(),
                "low": low,
                "high": high,
                "note": note,
            }
        )
    return pd.DataFrame(rows).sort_values("difference", ascending=False).reset_index(drop=True)


def player_comparison(data, y_prob, rng, minimum=MIN_PLAYER_EXAMPLES, simulations=SIMULATIONS):
    """
    Each player's rate of reaching the box against expected, for players with at least `minimum` examples. Raw
    differences are pulled toward zero by empirical Bayes: the true spread between players is the observed spread
    minus what sampling alone would produce. A chance check simulates seasons from the predicted chances, in which
    no player differs from the model, and asks how often they are as spread out as the real one.
    :param data: DataFrame. From prepare.
    :param y_prob: Array. Predicted chances, aligned with data, from models that never saw the player's team.
    :param rng: numpy Generator.
    :param minimum: Integer. Fewest examples for a player to be included.
    :param simulations: Integer. Simulated seasons for the chance check.
    :return: Tuple. (players, check): players has one row per player (examples, actual, expected, raw, shrunk and
             its 95% range), sorted by shrunk; check holds players, the observed spread statistic, the simulated
             mean and 95th percentile, the share of seasons at least as spread out as the real one (counting the
             real one among them, so it is never zero), and the estimated true spread (standard deviation of true
             differences).
    """
    df = data.assign(y_prob=y_prob, residual=data["y"] - y_prob, variance=y_prob * (1 - y_prob))
    grouped = df.groupby("player_id")
    players = pd.DataFrame(
        {
            "examples": grouped.size(),
            "actual": grouped["y"].mean(),
            "expected": grouped["y_prob"].mean(),
            "raw": grouped["residual"].mean(),
            "se": np.sqrt(grouped["variance"].sum()) / grouped.size(),
        }
    )
    players = players[players["examples"] >= minimum]
    true_variance = max(0.0, players["raw"].var() - (players["se"] ** 2).mean())
    weight = true_variance / (true_variance + players["se"] ** 2)
    players["shrunk"] = players["raw"] * weight
    shrunk_se = np.sqrt(weight) * players["se"]
    players["low"] = players["shrunk"] - 1.96 * shrunk_se
    players["high"] = players["shrunk"] + 1.96 * shrunk_se

    # the spread statistic: each player's difference measured in his own standard errors, squared and summed
    observed = ((players["raw"] / players["se"]) ** 2).sum()
    kept = df[df["player_id"].isin(players.index)]
    codes = pd.factorize(kept["player_id"])[0]
    counts = np.bincount(codes)
    standard_errors = np.sqrt(np.bincount(codes, weights=kept["variance"])) / counts
    chances = kept["y_prob"].to_numpy()
    simulated = np.empty(simulations)
    for i in range(simulations):
        outcomes = (rng.random(len(chances)) < chances).astype(float)
        residuals = np.bincount(codes, weights=outcomes - chances) / counts
        simulated[i] = ((residuals / standard_errors) ** 2).sum()
    check = {
        "players": len(players),
        "observed": observed,
        "simulated mean": simulated.mean(),
        "simulated 95th percentile": np.percentile(simulated, 95),
        # the real season counts as one possible outcome, so a finite simulation never claims a chance of zero
        "share as spread out": ((simulated >= observed).sum() + 1) / (simulations + 1),
        "true spread": np.sqrt(true_variance),
    }
    players = players.sort_values("shrunk", ascending=False).reset_index()
    return players, check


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
    :return: String. The report as markdown.
    """
    rng = np.random.default_rng(SEED)
    examples = pd.read_csv(PROCESSED_DIR / "model_examples.csv")
    opportunities = pd.read_csv(PROCESSED_DIR / "opportunities.csv")
    data, dropped = prepare(examples, opportunities)

    by_match = held_out_predictions(logistic, data, "match_id")
    by_team = held_out_predictions(logistic, data, "team")
    baseline = np.zeros(len(data))
    for match_id in data["match_id"].unique():
        held = (data["match_id"] == match_id).to_numpy()
        baseline[held] = data.loc[~held, "y"].mean()
    without_state = held_out_predictions(lambda: logistic(["position_group", "started"]), data, "match_id")
    benchmark = held_out_predictions(boosted, data, "match_id")
    testing = pd.DataFrame(
        {
            "average rate only": scores(data["y"], baseline),
            "logistic regression (the model)": scores(data["y"], by_match),
            "the model without game state": scores(data["y"], without_state),
            "boosted trees (benchmark)": scores(data["y"], benchmark),
        }
    ).T.reset_index(names="model")
    # one chance for everyone in a match ranks nobody, so its AUC means nothing
    testing.loc[testing["model"] == "average rate only", "AUC"] = np.nan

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
            "last 4 matches, from a model of the first 16": scores(data.loc[late, "y"], by_date),
            "same 4 matches, each left out in turn": scores(data.loc[late, "y"], by_match[late]),
            "each team, from a model of the others": scores(data["y"], by_team),
            "players seen on camera only": scores(
                seen["y"], held_out_predictions(logistic, seen, "match_id")
            ),
            "moves that end in a cross only": scores(
                crosses["y"], held_out_predictions(logistic, crosses, "match_id")
            ),
            "within 30 m at the start, seen on camera": scores(
                data.loc[near & (data["seen"] == 1).to_numpy(), "y"],
                by_match[near & (data["seen"] == 1).to_numpy()],
            ),
            "within 30 m at the start, position estimated": scores(
                data.loc[near & (data["seen"] == 0).to_numpy(), "y"],
                by_match[near & (data["seen"] == 0).to_numpy()],
            ),
        }
    ).T.reset_index(names="check")

    effects, coefficients = striker_effects(data, RESAMPLES, rng)
    teams = team_comparison(data, by_team, rng)
    teams_without_state = team_comparison(
        data, held_out_predictions(lambda: logistic(["position_group", "started"]), data, "team"), rng
    )
    teams["difference without game state"] = teams["team"].map(
        teams_without_state.set_index("team")["difference"]
    )
    players, check = player_comparison(data, by_team, rng)
    players = players.join(player_details(data), on="player_id")
    moves = move_accuracy(data, by_match)

    percent = ["accuracy", "always no", "balanced accuracy", "precision", "recall"]
    columns = ["log loss", "AUC", "accuracy", "always no", "balanced accuracy", "precision", "recall"]
    parts = [
        "# Expected box arrivals: model report",
        "Generated by `python -m tracking_crosses.model`, following [`docs/model_plan.md`](../docs/model_plan.md).",
        "## Data",
        (
            f"{len(data):,} attackers without the ball, within 45 m of the goal line when the ball went wide, in "
            f"{data['match_id'].nunique()} matches and {data['team'].nunique()} teams. {dropped} examples were "
            f"dropped for a missing input. {data['y'].sum():,} ({format_percent(data['y'].mean())}) were in the box "
            "when the move ended."
        ),
        "## Testing: each match predicted by a model that never saw it",
        markdown_table(testing[["model"] + columns], percent_columns=percent),
        "Calibration, in tenths of the predicted chance:",
        markdown_table(calibration(data["y"], by_match), percent_columns=["predicted", "actual"]),
        (
            f"Per move, the predicted number of attackers in the box (the sum of the chances, rounded) is exactly "
            f"right in {format_percent(moves['exactly right'])} of {moves['moves']:,} moves and within one in "
            f"{format_percent(moves['within one'])}; the average miss is {moves['average miss']:.2f} attackers."
        ),
        "## Checks",
        markdown_table(checks[["check"] + columns], percent_columns=percent),
        "## What the model says: an example striker",
        (
            "A centre forward 25 m from the goal line, 2 m to the ball's side, standing still, with five defenders "
            "between him and the goal; the ball has been passed to a teammate out wide, whose nearest defender is "
            f"5 m away, and the score is level. Ranges come from refitting the model on {RESAMPLES} seasons of "
            "matches drawn at random with repeats."
        ),
        markdown_table(
            effects, percent_columns=["chance", "low", "high", "change (points)", "change low", "change high"]
        ),
        "Coefficients (numeric inputs per standard deviation), with the same ranges:",
        markdown_table(coefficients),
        "## Teams: attackers in the box per move, actual against expected",
        (
            "Each team is predicted by a model built on the other twelve. Teams with one or two matches are "
            "unreliable. Game state is tangled up with team (some teams were losing for most of their matches), so "
            "the difference without it is shown too."
        ),
        markdown_table(teams),
        "## Players: rate of reaching the box against expected",
        (
            f"{check['players']} players with at least {MIN_PLAYER_EXAMPLES} examples, each predicted by a model "
            "built without his team. Raw differences are pulled toward zero by empirical Bayes. In "
            f"{SIMULATIONS:,} seasons simulated from the model, where no player differs from it, plus the real one, "
            f"{format_percent(check['share as spread out'])} were at least as spread out as the real one (spread "
            f"statistic {check['observed']:.1f} against a simulated average of {check['simulated mean']:.1f}). The "
            f"estimated true spread between players is {check['true spread']:.3f}. The by-position repeat in the "
            "plan is left out: position is an input, so the model matches each position's average by design."
        ),
        markdown_table(
            players[
                [
                    "player",
                    "team",
                    "position",
                    "examples",
                    "actual",
                    "expected",
                    "raw",
                    "shrunk",
                    "low",
                    "high",
                ]
            ],
            percent_columns=["actual", "expected", "raw", "shrunk", "low", "high"],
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
