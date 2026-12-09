# Model plan

Written on 9 December 2026, before the model below was run. Earlier exploration had already fitted a first
version of it, trained on every team except Auckland, and compared Auckland with other teams; that work is
described alongside the results.

## The question

When the ball reaches a wide player near the opponent's box, his teammates have to decide whether to get into
the box. The model estimates, for each teammate at that moment, the chance that he is in the box when the move
ends. We then ask what raises or lowers that chance, and whether some teams and players get there more often
than the model expects.

## What the model knows

Only what can be seen when the ball goes wide:

- **The player:** where he is, which way and how fast he is moving (over the previous half-second), and his
  position.
- **The ball:** where it is, how it got there, and how closely the player on it is marked.
- **The defenders:** how many are between him and the goal, and how close the nearest one is.
- **The score:** whether his team is winning, drawing or losing.

It does not know which team or player he is, or anything that happens later, such as how long the move lasts
or how it ends.

The examples are every attacker without the ball who is within 45 m of the goal line when the ball goes wide,
in all 20 matches and all 13 teams. Examples with a missing input are dropped and counted. "In the box" means
the nine zones inside the penalty box.

## How it is built

Logistic regression, because it is simple and its effects can be explained to a coach. Boosted trees are also
fitted, only as a benchmark: they show whether a more flexible method finds anything the simple model misses.
Whatever they score, logistic regression remains the model.

## How it is tested

Each match is hidden in turn, a model is built from the other 19, and the hidden match is predicted. Every match
is predicted once, by a model that never saw it, and the scores combine all 20: log loss, AUC, accuracy against
always predicting "not in the box", balanced accuracy, precision, recall, calibration by tenths of the predicted
chance, and how often the predicted number of attackers in the box is right for each move.

Checks: predicting the last four matches of the season from the first sixteen; predicting each team from a
model that never saw that team; players seen on camera only; moves that end in a cross only; and whether the
model is suspiciously better for players whose positions SkillCorner estimated, which would suggest leakage.

## What it says about the game

How much each input matters, shown through an example striker. The uncertainty comes from rebuilding the model
200 times on matches drawn at random with repeats, and reporting the middle 95% of the answers. Game state is
new here; its effect is reported, and so is the change in the scores when it is added, whatever they show.

## Teams

For each team: given where its players were, did more or fewer reach the box than expected? Each team is judged
by a model built only on the other teams. All 13 are shown, with the number of matches behind each; teams with
one or two matches are flagged as unreliable.

## Players

The same question for every player with at least 30 examples (131 players), judged by a model built without
his team. Two safeguards keep luck from passing as skill:

- Small samples are pulled toward the average, more strongly the fewer examples a player has (empirical Bayes).
- The model's own chances are used to simulate 1,000 seasons in which no player differs from the average. If
  the real players are not more spread out than the simulated ones, the finding is that 20 matches cannot tell
  players apart.

Every qualifying player is shown, not only the most striking ones. The same analysis is repeated by position.

## What is published

All of the above, including what did not work: the comparison of Auckland with the rest of the league, the
benchmark models, and the different ways of splitting the data for testing.
