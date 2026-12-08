# Using Player Tracking Data to Analyze Crossing Opportunities in Football

When a team gets the ball out wide, it has an opportunity to cross the ball into the box. Player tracking
data shows what different teams make of it: how many players arrive in the box, which positions they take
up, and when.

This project is designed to explore that information with SkillCorner's event and player tracking data from the 
2024/25 A-League, the top division in Australia and New Zealand. I used the data to identify crossing opportunities 
and examine what players without the ball are doing. Auckland FC are compared with the rest of the league, to 
separate their habits from what any team would do.

## The questions

1. **How many** attackers should a defense expect in the box?
2. **Where** do they go?
3. **When** do they arrive: before the ball goes wide, before the cross, or while it is in the air?
4. Does it change with **how the ball got wide**: a pass, a dribble, a throw-in, or a turnover?
5. Does it change with **which wing** the ball is on?
6. Does it change with **how close to the goal line** the ball gets?

## The model

The next step after the above questions are answered is a model, trained on all other teams in the league, of which 
players end up in the box given where everyone is when the ball goes wide. Comparing Auckland with what the model 
expects will show whether they commit more or fewer players than a typical team would from the same position.

## Definitions

**A crossing opportunity** starts when a player has the ball in the "crossing area", which is defined here as the 
attacking third, wider than the penalty box. It ends when the ball is passed into the box, passed or dribbled somewhere 
else, lost, shot or out of play. Passes between teammates inside the crossing area merely continue the same 
crossing opportunity. Set plays, including short corners, are left out because extra players have already come up for 
them. The 20 matches contain 1,818 crossing opportunities, 360 of them Auckland's.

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
PySport: 20 matches between November 2024 and May 2025. Auckland FC play in seven of them and no other team is in
more than four, which is what made Auckland the ideal candidate for the project. Seven matches is still a small
sample, of course.

The tracking comes from the TV broadcast at a rate of **10 frames per second**, which provides a wealth of 
positional data for the players and the ball. However, we can only be certain about what the camera
shows, and SkillCorner estimates the rest. The audit measures what that costs, with every match in 
[`reports/audit_summary.md`](reports/audit_summary.md):

- **A significant portion of match time has no tracking.** This is probably mainly replays and other footage not 
  tracking live play. It represents 19%-34% of the time, depending on the match.
- **Many player positions are estimated.** Only 49%-66% of player positions, depending on the match, were seen on camera.
- **The camera follows the ball, which helps in this analysis.** The player on the ball is seen at 94%-98% of first
  touches.
- **Events and tracking agree.** When the player on the ball is on camera, the two datasets place him within 1m of 
  each other at least 96% of the time in every match.

Because of the way the data was collected, every position in the dataset is marked as seen or estimated. The popular
[kloppy](https://github.com/PySport/kloppy) loader drops that flag
([issue #639](https://github.com/PySport/kloppy/issues/639)), so `load.py` reads the files directly.

## What's here

```
src/tracking_crosses/
  download.py       fetches the matches from SkillCorner's repository
  load.py           reads them into pandas
  audit.py          checks data quality and writes reports
  zones.py          defines the crossing area and the ten zones
  opportunities.py  finds the crossing opportunities
  attackers.py      follows every attacker through each one
  build.py          runs the last two on every match and saves the tables
  paths.py          where files are kept
reports/            the audit of all 20 matches, and one match in full
tests/
```

## Running it

With [uv](https://docs.astral.sh/uv/) installed:

```
uv sync                                          # Python 3.13 and the locked packages
uv run python -m tracking_crosses.download --all # about 1.9 GB, into data/raw/
uv run python -m tracking_crosses.audit --all    # writes reports/audit_summary.md
uv run python -m tracking_crosses.build          # writes the two tables to data/processed/
uv run pytest
```

## License

The code is MIT-licensed (see [`LICENSE`](LICENSE)). The data belongs to SkillCorner and is not included.
