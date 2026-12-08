# Using Player Tracking Data to Analyze Crossing Opportunities in Football

When a team gets the ball out wide, it has an opportunity to cross the ball into the box. Player tracking
data shows what different teams make of it: how many players arrive in the box, which positions they take
up, and when.

This project is designed to explore that information with SkillCorner's event and player tracking data from the
2024/25 A-League, the top division in Australia and New Zealand. Auckland FC are compared with the rest of the
league, to separate their habits from what any team would do.

So far, it downloads, loads and audits the data.

## The data

The data is [SkillCorner Open Data](https://github.com/SkillCorner/opendata), released by SkillCorner with
PySport: 20 matches between November 2024 and May 2025. The tracking comes from the TV broadcast at 10 frames per
second, and SkillCorner estimates the positions of players who are off camera.
[`reports/audit_summary.md`](reports/audit_summary.md) shows how much of each match was seen.

## Running it

With [uv](https://docs.astral.sh/uv/) installed:

```
uv sync                                          # Python 3.13 and the locked packages
uv run python -m tracking_crosses.download --all # about 1.9 GB, into data/raw/
uv run python -m tracking_crosses.audit --all    # writes reports/audit_summary.md
uv run pytest
```

## License

The code is MIT-licensed (see [`LICENSE`](LICENSE)). The data belongs to SkillCorner and is not included.
