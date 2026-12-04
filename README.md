[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tranquilnaturevista-code/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tranquilnaturevista-code/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

An offline forecaster that reads one snapshot of Roblox game records and
writes the ranked shortlist of games under 25,000 visits most likely to pass
100,000 visits within the next 30 days.

**Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)** ($500, 15 places, closes 2026-12-06 20:00 UTC).

## How it works

`main.py` (Python 3.13, standard library only, no network, deterministic)
reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` — at most 10 eligible game ids, likeliest first — to
`/output/<id>.out`.

1. **Robust trajectory.** Per game, a Theil–Sen fit of `log(daily visits + 1)`
   over its active days gives a growth slope and a current level that a
   one-day spike cannot distort (a spike day is a single outlier among 14
   points). Spike games score near zero: their spike fades within days.
2. **Forecast, not just momentum.** An OLS model fitted on the kit's 12
   practice snapshots (2,325 games, 68 breakouts) predicts
   `log(future 30-day daily average / current level)` from slope, recent
   slope, spike size, favorites share, session length, age, week drift and
   new-launch interactions. A game's breakout chance is the probability its
   predicted multiple clears the visits it still needs — so a game close to
   the 100k line needs less growth than a far one, and a flat game with
   strong favorites/session signals can still rank.
3. **Week type.** The drift of established games' daily totals, and how many
   games grow fast, reveal the kind of week. A week with falling drift and
   almost no fast growers is answered with an empty list (a no-breakout week
   only passes on an empty list); a viral week gets a full list of 10.
4. **List length.** The length maximises the expected checker score under a
   Poisson prior on the number of breakouts: short lists in quiet weeks
   (extra picks dilute the nDCG-like score), long lists in viral weeks.

## Practice results (kit reference checker, bar 0.4)

| case | score | case | score | case | score |
| ---- | ----- | ---- | ----- | ---- | ----- |
| ex1  | 1.000 | p05  | 0.442 | p09  | 0.552 |
| p01  | 0.469 | p06  | 0.311 | p10  | 1.000 |
| p02  | 0.195 | p07  | 0.631 | p11  | 1.000 |
| p03  | 0.765 | p08  | 0.778 | p12  | 1.000 |

11 of 13 public examples pass (84/100 dev points). The honest
leave-one-snapshot-out estimate (coefficients refit without the tested
snapshot) is 10/12 practice snapshots at bar 0.4, mean score 0.639.

## Run locally

```sh
mkdir -p /tmp/in /tmp/out
cp <kit>/examples/input/*.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/p01.in <kit>/examples/reference/p01.out /tmp/out/p01.out
```

Two runs over the same inputs produce byte-identical outputs. Runtime is
about 0.02 s per snapshot, far inside the 2-second cap.
