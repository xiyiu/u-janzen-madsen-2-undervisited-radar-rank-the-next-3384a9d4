[![make.fun · u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xiyiu/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/xiyiu/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4?utm_source=github&utm_medium=readme&utm_campaign=u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — rank the next Roblox breakout

A single-file Python 3.13 program (`main.py`, stdlib only, no network) that
reads one Roblox snapshot JSON from `$MAKEFUN_INPUT_DIR` (or `/input`) and
writes a ranked shortlist of at most 10 game ids to `$MAKEFUN_OUTPUT_DIR`
(or `/output`), one `<id>.out` per `<id>.in`. It ranks the eligible games
(under 25,000 total visits) most likely to pass 100,000 visits within the
30 days after the snapshot.

## Method

An ensemble of four rankers, averaged by normalised rank (weights 0.4 /
0.3 / 0.15 / 0.15), fitted offline on the kit's 12 public practice
snapshots (whose 30-day outcomes are known):

1. **Logistic regression** P(breakout) on 17 robust per-game features
   (sustained level as the median of the last 3 active days, spike-robust
   growth slopes, favourites share, session length, age, visits still
   needed to reach 100k, and new-launch interactions).
2. **OLS regression** on log(30-day future visits), turned into
   P(visits + future >= 100,000) with the residual sigma.
3. **h1** = sustained level x (1 + recent trend).
4. **h4** = the same level projected 30 days forward at the recent growth
   rate (growth ~10 days, then flat), divided by visits still needed.

List length maximises the expected DCG score given the logistic model's
expected number of breakouts. A week-level gate outputs an empty list
when the whole platform is cold (platform drift, median per-game drift
and last-3-days/first-3-days ratio all below their midpoints): on a week
where nothing broke out any pick scores 0, while an empty list scores 1.

## Results (kit's `grade-local`, process driver)

- **84 / 100 points, 11 of 13 dev examples passed** (ex1 4/4; p02, p03,
  p05–p12 8/8 each; p01 and p04 miss the 0.4 bar).
- Leave-one-snapshot-out mean checker score 0.64; expected hidden-final
  score ~70/100 by the 0.2/0.4/0.6 bar pass rates.
- Runtime ~0.05 s per case (cap 2 s); two runs produce byte-identical
  outputs (L1 regrade reproduced byte for byte).
- Entry size: 13,430 bytes (3,819 bytes compressed), one file.

## Why this shape

- A single-day spike (last day 10–30x the baseline) looks like explosive
  growth but fades within days; medians, not means, keep it from
  masquerading as a sustained run-rate.
- Breakouts do not already run at the rate they need (no breakout's
  last-3-day average reaches (100k − visits)/30), so the model must
  extrapolate growth — level alone scores ~0.03.
- New launches (age ≤ 5) are about a third of breakouts but show no
  trend/growth yet, so they are scored mainly on launch level, favourites
  share and session length.
- A few flat games break out later for reasons nothing in the snapshot
  shows; they are accepted as misses rather than chased (chasing them
  costs more in false positives than it gains).
