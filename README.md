# Using Player Tracking Data to Analyze Crossing Opportunities in Football

I built this project to get comfortable with player tracking data: how it is collected, where it is
incomplete, and what it takes to model it successfully. The subject is crossing. When a team gets the ball out
wide, it has an opportunity to cross the ball into the box, and tracking data shows what the other players do
with that moment: who gets into the box, and what decides whether they make it.

The data is SkillCorner's free event and tracking data from 20 matches of the 2024/25 A-League, the top
division in Australia and New Zealand.

## What I found

Full results are in [`reports/model_report.md`](reports/model_report.md).

**About one attacker is in the box at the end of a crossing opportunity.** Of the 11,245 attackers within 45 m
of the goal line when the ball went wide, 17.7% were in the box when the opportunity ended: 1.1 per
opportunity. Center forwards got there 39% of the time and wide attackers 24%; full backs, midfielders and
central defenders 4% to 7%.

**The model predicts which attackers get there, and how many.** A logistic regression estimates each
attacker's chance of being in the box when the opportunity ends, using only what is known when the ball goes
wide: where he and the ball carrier are, how fast he is moving and in which direction, where the defenders
are, his position, how the ball got wide and the score. Tested on matches it never saw:

- it is right 90.0% of the time, against 82.3% for always saying "no" (most attackers don't get there);
- when it says an attacker will get there, it is right 79% of the time, and it picks out 60% of those who do;
- it ranks attackers well: shown one who got there and one who didn't, it gives the higher chance to the one
  who did 92% of the time (AUC 0.92);
- its chances can be taken at face value: in every tenth of its predictions, from lowest to highest, the
  predicted and actual rates are within 1.2 percentage points of each other;
- adding up the chances in one opportunity predicts how many attackers will be in the box: exactly right 49%
  of the time, within one 77%, and off by 0.69 attackers on average;
- it ranks well within every position, from wide attackers (AUC 0.86) to central defenders (0.98).

**A more flexible model barely helps.** Boosted trees, which can find curves and interactions that a logistic
regression can't, improve the log loss by less than 1% (0.246 against 0.248). The simple model, whose effects
can be read off and explained, gives up almost nothing.

**The results hold up.** Predicting each team with a model that never saw that team, testing the last four
matches on a model built from the first 16, using only players seen on camera, or only opportunities that end
in a cross all give similar results.

**What decides whether an attacker gets there.** I changed one thing at a time and measured the impact on the
model's predictions across all the attackers. Some highlights of that analysis include:

- **Attackers moving toward goal are more likely to end up in the box.** A center forward standing still 25 m
  from goal has a 12.3% chance of arriving in the box. If instead he is moving toward goal at 4 m/s his chance
  jumps to 37.2%.
- **Defenders between the attacker and the goal are expected to hold him back.** Adding one more defender
  lowers the average chance of arriving in the box from 17.7% to 16.2%. For our static center forward
  mentioned above, his 12.3% chance of arriving in the box becomes 8.5% with two more defenders and 17.4% with
  two fewer.
- **Pressure on the ball carrier lowers everyone's chance.** With a defender 1.5 m from the ball carrier, our
  static center forward 25 m from goal has his chance fall from 12.3% to 9.1%; with 10 m of space for the ball
  carrier it rises to 18.5%.
- **A player's role matters less than where the player is.** Center forwards end up in the box 39% of the time
  and full backs 6%, which seems like a huge difference. But when put in the same situation, the gap shrinks
  to 19.7% for the CF against 15.2% for the FB. The gap doesn't fully close, however, and midfielders (14.7%)
  and wide attackers (17.6%) also get there less often than center forwards so there is clearly some impact
  for a player's role in the model. The estimate for central defenders (20.5%) is too uncertain to tell apart
  from center forwards, given the far fewer times the central defenders began an opportunity within 45 m from
  goal.
- **Throw-ins lead to fewer arrivals** (14.5% against 18.2% after a pass), perhaps because the defense is set.
  Dribbling into the crossing area makes no difference (18.3%).
- **The score makes no clear difference.** Attackers on a losing team get there slightly more often (18.9%
  against 17.3% when drawing), but 17.3% is inside the 95% confidence interval, and the model is just as
  accurate without the score.
- **Some things matter little:** how far from goal the ball carrier is (16.5% when 5 m farther out), how wide
  he is (17.8%), and how close the attacker's own nearest defender is (17.4% per extra meter).

Most of what we see here is not earth-shattering. We don't need an "arrivals in the box" model to tell us that
tracking runners, pressuring a player with the ball out wide, or getting goalside of attackers are good
strategies for preventing threatening crosses with players in the box. But it does show that the tracking data
can be used to confirm what we perceive to be true about defending.

**Teams.** Each team was predicted by a model trained without it, and compared with what actually happened:

- **Auckland FC put 0.11 more attackers in the box per opportunity than expected** (1.19 against 1.09; 95%
  confidence interval +0.01 to +0.21, from 7 matches). Over their 51 crossing opportunities a match, that is
  about 5.6 more arrivals a match.
- **Central Coast Mariners put 0.25 fewer** (0.83 against 1.08; −0.45 to −0.04, from 4 matches): about 8 fewer
  a match.
- **No other team is clearly different.** Teams with two or three matches have intervals too wide to say
  anything (Western Sydney: −2.00 to +2.06).
- **The score and the team are tangled.** The Mariners were losing for 87% of their attackers' observations,
  Auckland for 8%. Leaving the score out of the model shrinks both gaps (+0.06 and −0.15), so part of each
  could be the score rather than the team.
- **Two gaps out of twelve teams is not much more than chance.** With twelve teams tested at 95%, about one
  would look different by chance alone. Both are worth a closer look, not established.

**Players.** 131 players had at least 30 observations:

- **The raw gaps look large but are mostly noise.** M. Francois got there 11.1 points more often than expected
  (47 observations), D. Arzani 8.0 points less often (106). Once each gap is shrunk toward zero according to
  how much evidence is behind it, every player is within 2 points of expected, and none is clearly different.
- **There is only weak evidence that players differ at all** (p = 0.073). If they do, the typical player is
  about 1.6 points above or below expected, against an average rate of 17.7%.
- **The conclusion to draw here, and with the teams above, is that we need more data, as explained below.**

## Limitations

**The data**

- **Few matches, unevenly spread.** 20 matches from one season of one league. Auckland FC play in 7, Newcastle
  in 1 and most teams in 2 to 4, so any team or player figure rests on very few games, and Auckland weigh most
  in anything pooled. There was no other league or season to test on.
- **Broadcast tracking.** Positions come from the TV picture at 10 frames per second. Players off camera have
  their positions estimated by SkillCorner (only 49% to 66% of positions are seen, depending on the match),
  and 19% to 34% of each match has no tracking at all.
- **Estimated positions may use the future.** SkillCorner's estimate for an off-camera player appears to use
  where he later reappears, which could leak the answer into the model. The model is no more accurate for
  estimated players than for seen ones (within 30 m of goal, AUC 0.881 against 0.898), so there's no sign of
  it, but it can't be ruled out.
- **Off-camera players are harder to read.** Estimated positions move less than seen ones, so their speeds are
  possibly understated, and off-camera players get into the box less often than their positions suggest (15.5%
  against 18.1% on camera, all else equal). The model allows for this with an "on camera" feature, but I can't
  tell whether the camera tends to frame the players involved or the estimates miss movement.
- **Speeds are not smoothed.** They come from positions half a second apart, with no filtering.
- **Some definitions are SkillCorner's.** Who a pass was meant for, and where one player's possession ends and
  the next begins, come from SkillCorner's event data.

**The design**

- **The definitions are my choices, and I didn't test alternatives.** The crossing area, what ends an
  opportunity, the 45 m limit and "in the box" as the nine zones (leaving out Outside Edge, where cut-backs
  go) are judgment calls. The results could change with other choices.
- **Arrival is judged when the opportunity ends: for a cross, at the moment it is struck.** Runners who reach
  the box while the ball is in the air count as not arriving. Few opportunities are affected: only 297 of the
  1,805 in the model (16%) end in a cross whose arrival is tracked. In those, 259 of the 818 attackers in the
  box when the cross arrived (32%) got there during its flight, but that is only 2.3% of all 11,245 attackers
  in the model.
- **The model only knows the start.** What happens after the ball goes wide, including how long it stays out
  wide, isn't in it, because that is only known afterward. So a team whose wide players keep the ball longer
  will look above expected even if its runners are ordinary; Auckland's +0.11 could partly be this.
- **Attackers are predicted one at a time.** Attackers in the same opportunity share a situation, and the
  model doesn't know about teammates' runs: two runners heading for the same space are predicted
  independently.
- **Effects are assumed to add up.** A logistic regression can't learn, say, that speed matters more close to
  goal. Boosted trees, which can, did less than 1% better, so little is lost overall, but single effects could
  differ in particular situations.
- **These are associations, not causes.** The effects describe how arrival rates differ between situations,
  not what would happen if a player changed one thing. Pressure on the ball carrier, for example, may work
  through shorter opportunities rather than directly. Changing one thing at a time can also describe
  situations that rarely happen.
- **The score was a late addition.** It was added to the first version of the model when I wrote
  [`docs/model_plan.md`](docs/model_plan.md), to see whether it helped. It doesn't (the model is just as
  accurate without it), and it is tangled with team.
- **Positions are SkillCorner's groups.** One per player per match, so they don't capture roles such as an
  inverted full back.

**Teams and players**

- **"Expected" means what other teams' attackers did in the same situations.** It is the league norm, not a
  standard of good play.
- **Team and player can't be separated.** With settled lineups, Auckland's left back is F. De Vries in every
  match, so a player's number partly reflects his team's tactics and his role in them.
- **Player identities are not perfect.** SkillCorner says about 97% of the player identities in the data are
  accurate, so some observations may be credited to the wrong player.
- **The player test treats every observation as independent.** If a player's matches differ (opponent,
  tactics), his results vary more than the test allows for, and the evidence that players differ (p = 0.073)
  is weaker still.
- **The 30-observation minimum for players is a judgment call.**
- **The end-of-season check uses only the last 4 matches.**

## What I learned about tracking data

Broadcast tracking only sees what the camera shows. The audit in
[`reports/audit_summary.md`](reports/audit_summary.md) measures what that costs:

- **A significant portion of match time has no tracking.** This is probably mainly replays and other footage
  not tracking live play. It represents 19%-34% of the time, depending on the match.
- **Many player positions are estimated.** Only 49%-66% of player positions, depending on the match, were seen
  on camera.
- **The camera follows the ball, which helps in this analysis.** The player on the ball is seen at 94%-98% of
  first touches.
- **Events and tracking agree.** When the player on the ball is on camera, the two datasets place him within 1
  m of each other at least 96% of the time in every match.

SkillCorner's estimates of off-camera players appear to use where a player later reappears, which could leak
the answer into a model. The model is no better for estimated players than for seen ones, so there is no sign
of that here. Players off camera are, however, about 3 points less likely to reach the box than their
positions suggest: either the camera tends to frame the players involved in an attack, or estimated positions
understate movement. I can't tell which.

Every position in the data is marked as seen or estimated. The popular
[kloppy](https://github.com/PySport/kloppy) loader drops that flag ([issue
#639](https://github.com/PySport/kloppy/issues/639)), so `load.py` reads the files directly.

## How it was tested

- **By match, not at random.** Attackers in the same crossing opportunity share one situation, so a random
  split would test the model partly on situations it had seen. Each match is predicted by a model built from
  the other 19.
- **Against the end of the season.** A model built on the first 16 matches predicts the last 4 as well as when
  those 4 are left out one at a time, so there is no sign of drift over the season.
- **Planned before it was run.** [`docs/model_plan.md`](docs/model_plan.md) was committed before the results,
  and the report follows it. Where the plan was wrong (a by-position comparison that is empty by construction,
  because position is a feature), the report says so.

## What I tried that didn't work

The project started as a comparison of Auckland FC, the team with the most matches in the data (seven), with
the rest of the league: how many players they get into the box, where and when. On almost every measure,
Auckland's numbers were within what chance would produce. With seven matches, only a large difference could
have shown up. The one clear difference, that Auckland cross more often, came from the event data rather than
the tracking. That exploration led to the model, which allows for each player's situation and so can make a
fairer comparison. A k-nearest-neighbors model and boosted trees were also tried; neither did meaningfully
better than the logistic regression.

## Definitions

**A crossing opportunity** starts when a player has the ball in the "crossing area", which is defined here as
the attacking third, wider than the penalty box. It ends when the ball is passed into the box, passed or
dribbled somewhere else, lost, shot or out of play. When the ball is passed into the box, the opportunity ends
as it is played, not when it arrives. Passes between teammates inside the crossing area merely continue the
same crossing opportunity. Set plays, including short corners, are left out because extra players have already
come up for them. The 20 matches contain 1,818 crossing opportunities. The model uses 1,805 of them: in 5, no
attacker was within 45 m of the goal line, and in 8, every attacker was excluded for missing values.

**A pass into the box** is one that enters any of the ten zones below, or was meant for a player in one
according to SkillCorner, the data provider. It counts whether or not a teammate gets it.

**The ten zones** follow the pitch markings, with "near" meaning the ball's side. The first nine fill the
penalty box. Outside Edge, where cut-backs often go, is counted separately.

```
goal line   +-----------+-------+==goal===+-------+-----------+
            |           |  Far  |  Goal   | Near  |           |
            |           |Post 1 | Front 1 |Post 1 |           |
 6 yards    |    Far    +-------+---------+-------+   Near    |
            |   Zone    |  Far  |  Goal   | Near  |   Zone    |   ball on
            |           |Post 2 | Front 2 |Post 2 |           |   this wing
12 yards    |           +-------+---------+-------+           |
            |           |       Inside Edge       |           |
18 yards    +-----------+-------------------------+-----------+
                        |      Outside Edge       |
24 yards                +-------------------------+
```

## The data

The data is [SkillCorner Open Data](https://github.com/SkillCorner/opendata), released by SkillCorner with
PySport: 20 matches between November 2024 and May 2025, covering 13 teams. The tracking comes from the TV
broadcast at 10 frames per second. The raw files (about 1.9 GB) are downloaded on demand and are not stored in
this repository.

## What's here

```
src/tracking_crosses/
  download.py       fetches the matches from SkillCorner's repository
  load.py           reads them into pandas
  audit.py          checks data quality and writes reports
  zones.py          defines the crossing area and the ten zones
  opportunities.py  finds the crossing opportunities
  attackers.py      follows every attacker through each one
  features.py       builds the model's features
  build.py          runs the last three on every match and saves the tables
  model.py          fits, tests and applies the model, and writes its report
  paths.py          where files are kept
docs/model_plan.md  the model plan, written before the model was run
reports/            the data audit (all 20 matches, and one in full) and the model report
tests/
```

## Running it

With [uv](https://docs.astral.sh/uv/) installed:

```
uv sync                                          # Python 3.13 and the locked packages
uv run python -m tracking_crosses.download --all # about 1.9 GB, into data/raw/
uv run python -m tracking_crosses.audit --all    # writes reports/audit_summary.md
uv run python -m tracking_crosses.build          # writes the tables to data/processed/
uv run python -m tracking_crosses.model          # writes reports/model_report.md
uv run pytest
```

## License

The code is MIT-licensed (see [`LICENSE`](LICENSE)). The data belongs to SkillCorner and is not included.
