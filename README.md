[![make.fun](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![rank](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tranquilnaturevista-code/undervisited-radar/rank.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)
[![reward](https://make.fun/badge/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4/tranquilnaturevista-code/undervisited-radar/reward.svg)](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)

# Undervisited Radar — Rank the Next Roblox Breakout

An offline forecaster that reads one snapshot of Roblox game records and
writes the ranked shortlist of games under 25,000 visits most likely to
pass 100,000 visits within the next 30 days.

**Entry for the [make.fun bounty "Undervisited Radar: Rank the Next Roblox Breakout"](https://make.fun/bounty/u-janzen-madsen-2-undervisited-radar-rank-the-next-3384a9d4)** ($500, 15 paid places, closes 2026-12-06 20:00 UTC).

## How it works

`main.py` (Python 3.13, standard library only, no network, fully
deterministic) reads the snapshot from `/input/<id>.in` and writes
`{"ranked": [...]}` — at most 10 eligible game ids, likeliest first — to
`/output/<id>.out`.

1. **Robust trajectory.** For each game, a Theil–Sen line is fitted to
   `log(daily visits + 1)` over its active days. The median pairwise
   slope and median intercept shrug off a single spike day, so the
   fitted level at the snapshot is the game's real current pace, not
   its loudest day. A spike that fades within days scores near zero.
2. **Forecast, not just momentum.** A least-squares model fitted on the
   kit's 12 practice snapshots (2,273 eligible games) predicts
   `log(future 30-day daily average / current level)` from the slope,
   squared slope, last-7-days slope, spike size, favorites share,
   session length, age, active days, week drift and new-launch
   interactions. A game's breakout chance is the probability its
   predicted multiple clears the daily average it still needs to reach
   100k — so a game close to the line needs little growth, a far one
   needs a lot, and a flat game with strong favorites and session
   signals can still rank.
3. **Week type.** The drift of established games' daily totals, and how
   many games grow fast, reveal the kind of week. A week with falling
   drift and almost no fast growers is answered with an empty list,
   because on a week where nothing breaks out only the empty list
   scores at all; a viral week gets a full list of 10.
4. **List length.** The length maximises the expected checker score
   under a Poisson prior on the number of breakouts: the prior mean is
   4 plus one per fast grower beyond 8 (the practice snapshots show
   the fast-grower count tracks the breakout count almost
   one-for-one). Short lists in quiet weeks (extra picks dilute the
   score), long lists in viral weeks.

## Practice results (kit reference checker)

| case | score | pass | | case | score | pass |
| ---- | ----- | ---- |-| ---- | ----- | ---- |
| ex1  | 1.000 | ✅ | | p07  | 0.629 | ✅ |
| p01  | 0.469 | ✅ | | p08  | 0.857 | ✅ |
| p02  | 0.195 | ❌ | | p09  | 0.615 | ✅ |
| p03  | 0.765 | ✅ | | p10  | 1.000 | ✅ |
| p04  | 0.553 | ✅ | | p11  | 1.000 | ✅ |
| p05  | 0.454 | ✅ | | p12  | 1.000 | ✅ |
| p06  | 0.409 | ✅ | | | | |

12 of 13 public examples pass: **92/100 dev points** (ex1 is worth 4,
each practice snapshot 8, bar 0.4). The one miss is a quiet week with
only 2 breakouts (p02), where even the best possible list scores 0.259
— a ranking miss, not a list-length miss. The list-length prior was
revised after the first grading round (slope 0.35 → 1.0 per fast
grower): that flipped a normal week from fail to pass (p06: 0.311 →
0.409) and lifted a viral week (p07: 0.565 → 0.629), at the cost of one
normal week dropping from 0.586 to 0.454, still a pass.

## Run locally

```sh
mkdir -p /tmp/in /tmp/out
cp <kit>/examples/input/*.in /tmp/in/
MAKEFUN_INPUT_DIR=/tmp/in MAKEFUN_OUTPUT_DIR=/tmp/out python3 main.py
node <kit>/examples/reference/checker/pack/main.ts \
  <kit>/examples/input/p01.in <kit>/examples/reference/p01.out /tmp/out/p01.out
```

Two runs over the same inputs produce byte-identical outputs. Runtime
is about 0.015 s per snapshot, far inside the 2-second cap. The whole
repository is source-only and well under the 1 MiB limit.
