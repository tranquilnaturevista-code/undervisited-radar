#!/usr/bin/env python3
"""Undervisited Radar: rank the games most likely to pass 100,000 visits.

One snapshot goes in (/input/<id>.in) and one ranked shortlist comes out
(/output/<id>.out): {"ranked": [...]} with at most ten ids of games under
25,000 total visits, likeliest breakout first.  A breakout is a game whose
visits reach 100,000 within the 30 days after the snapshot.

Pure Python 3 standard library.  No network, no randomness, no clock, no
environment-dependent behaviour: identical input bytes always produce
identical output bytes.  Runs in well under a second per snapshot.

Method
------
1.  Robust trajectory.  For every game, log(daily visits + 1) is fitted
    against day with a Theil-Sen line (median pairwise slope, median
    intercept).  A one-day spike is a single outlier among fourteen points,
    so it barely moves the line, and the fitted level at the snapshot is
    the game's real current pace, not its loudest day.

2.  Growth forecast.  An ordinary-least-squares model predicts
    log(future 30-day daily average / current level) from the trajectory
    (slope, squared slope, last-7-days slope, spike size, fit quality),
    the game's staying power (favorites share, session length, and both
    interacted with "new launch"), its age, how many days it was active,
    the platform drift of the week, and how far it still has to go.
    The weights below are my own fit on the kit's 12 public practice
    snapshots (2,273 eligible games with at least two active days).
    A game's breakout probability is the normal-CDF chance that its
    predicted multiple clears the daily average it still needs to reach
    100k, under the fitted residual spread -- a game close to the line
    needs little growth, a far one needs a lot.

3.  Week type.  The drift of established games' daily totals (late half
    versus early half) plus the count of fast growers reveals the kind of
    week.  A falling platform with almost no fast growers is answered
    with an empty list: on a week where nothing breaks out, only the
    empty list scores at all.

4.  List length.  The length that maximises the expected checker score,
    where the expectation is taken over a Poisson prior on the number of
    breakouts (the score's denominator grows with the true breakout
    count, so extra picks are cheap in viral weeks and costly in quiet
    ones).  Short lists in quiet weeks, full lists in viral weeks.
"""
import json
import math
import os
import sys

# OLS weights, fitted by me on the kit's 12 practice snapshots (features
# in the order built by game_features below).  Residual SD of that fit.
WEIGHTS = [
    -2.155304, 0.558527, 4.776101, 1.340200, -0.171029, 1.898215,
    0.124217, -0.037738, 0.463757, 0.041411, 0.130408, -0.097505,
    2.057382, 0.178486, 0.149924, 0.370589,
]
RESID_SD = 0.619695

# Checker rank weights 1 / log2(rank + 1), ranks 1..10.
RANK_W = [1.0 / math.log2(i + 2) for i in range(10)]

ELIGIBLE_MAX = 25000
TARGET_VISITS = 100000
FORECAST_DAYS = 30


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def theil_sen(xs, ys):
    """Median pairwise slope, then median of y - slope * x as intercept.

    One wild day cannot move either number."""
    slopes = []
    n = len(xs)
    for i in range(n):
        xi, yi = xs[i], ys[i]
        for j in range(i + 1, n):
            if xs[j] != xi:
                slopes.append((ys[j] - yi) / (xs[j] - xi))
    if not slopes:
        return 0.0, (sum(ys) / len(ys) if ys else 0.0)
    slope = median(slopes)
    return slope, median([y - slope * x for x, y in zip(xs, ys)])


def pearson(xs, ys):
    n = len(xs)
    if n < 3:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs)
    dy = sum((y - my) ** 2 for y in ys)
    if dx <= 0.0 or dy <= 0.0:
        return 0.0
    return num / math.sqrt(dx * dy)


def platform_drift(games):
    """Late-half / early-half ratio of established games' daily totals.

    Only the days present in every established game's series are used,
    so the brief's 7-day example is never read as a collapse.  1.0 when
    there is nothing to measure."""
    series = []
    for game in games:
        try:
            if game.get("visits", 0) >= ELIGIBLE_MAX:
                daily = [float(v) for v in (game.get("daily_visits") or [])]
                if daily:
                    series.append(daily)
        except (TypeError, ValueError):
            continue
    if not series:
        return 1.0
    n = min(len(d) for d in series)
    half = max(1, n // 2)
    totals = [0.0] * n
    for daily in series:
        for i in range(n):
            totals[i] += daily[i]
    early = sum(totals[:half]) / half
    late = sum(totals[n - half:]) / half
    return late / early if early > 0 else 1.0


def game_features(game, drift):
    """Trajectory features for one game.

    Returns (feature vector, current level floored at 1, daily average
    still needed to reach 100k, raw slope, active-day count)."""
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(daily)
    active = [i for i, v in enumerate(daily) if v > 0]
    if len(active) >= 2:
        log_daily = [math.log(daily[i] + 1.0) for i in active]
        days = [float(i) for i in active]
        slope, intercept = theil_sen(days, log_daily)
        level = math.exp(intercept + slope * (n - 1)) - 1.0
        fit_corr = pearson(days, log_daily)
        recent = [i for i in active if i >= n - 7]
        if len(recent) >= 2:
            slope_recent, _ = theil_sen(
                [float(i) for i in recent],
                [math.log(daily[i] + 1.0) for i in recent])
        else:
            slope_recent = slope
        fitted = [math.exp(intercept + slope * i) - 1.0 for i in range(n)]
        peak = max(range(n), key=lambda i: daily[i])
        spike = daily[peak] / max(1.0, fitted[peak])
    elif len(active) == 1:
        slope = slope_recent = fit_corr = 0.0
        level = daily[active[0]]
        spike = 1.0
    else:
        slope = slope_recent = fit_corr = 0.0
        level = 0.0
        spike = 1.0
    visits = float(game.get("visits", 0))
    need = (TARGET_VISITS - visits) / FORECAST_DAYS
    level_floor = max(1.0, level)
    slope_c = max(-0.2, min(0.2, slope))
    slope7_c = max(-0.2, min(0.2, slope_recent))
    fav_share = float(game.get("favorites", 0)) / max(1.0, visits)
    session = float(game.get("avg_session_min", 0.0)) / 20.0
    age = float(game.get("days_since_release", 1))
    n_active = len(active)
    is_new = 1.0 if n_active <= 3 else 0.0
    features = [
        1.0,
        slope_c,
        slope_c * slope_c,
        slope7_c,
        math.log(max(1.0, spike)),
        fav_share,
        session,
        math.log(max(1.0, age)),
        drift,
        float(n_active),
        math.log(level_floor),
        is_new,
        fav_share * is_new,
        session * is_new,
        math.log(max(1.0, need / level_floor)),
        fit_corr,
    ]
    return features, level_floor, need, slope, n_active


def normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def expected_score(probs, lam, k):
    """Expected checker score for listing the top k ranked probabilities.

    The denominator depends on the true breakout count, so the
    expectation runs over a Poisson(lam) count (26 terms; the tail
    beyond that is negligible for lam <= 14).  k == 0 scores only when
    the week truly has no breakouts, which happens with probability
    exp(-lam)."""
    if k == 0:
        return math.exp(-lam)
    gain = sum(probs[i] * RANK_W[i] for i in range(k))
    denom_expect = 0.0
    for t in range(26):
        pt = math.exp(-lam) * lam ** t / math.factorial(t)
        m = max(k, min(t, 10))
        denom_expect += pt / sum(RANK_W[:m])
    return gain * denom_expect


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = platform_drift(games)
    scored = []
    fast_growers = 0
    for pos, game in enumerate(games):
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_MAX:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        feats, level, need, slope, _n = game_features(game, drift)
        predicted = sum(w * f for w, f in zip(WEIGHTS, feats))
        threshold = math.log(max(1.0, need / level))
        prob = normal_cdf((predicted - threshold) / RESID_SD)
        scored.append((prob, pos, gid))
        if slope > 0.15:
            fast_growers += 1
    if not scored:
        return []
    # No-breakout week: platform falling and almost no fast growers.
    if drift < 0.97 and fast_growers <= 6:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [item[0] for item in scored]
    lam = sum(probs)
    # Prior on the breakout count: at least 4, more when many games sprint.
    lam_prior = min(14.0, 4.0 + 0.35 * max(0, fast_growers - 8))
    lam_eff = max(lam, lam_prior)
    best_k, best_value = 0, expected_score(probs, lam_eff, 0)
    for k in range(1, min(10, len(probs)) + 1):
        value = expected_score(probs, lam_eff, k)
        if value > best_value:
            best_k, best_value = k, value
    return [item[2] for item in scored[:best_k]]


def process_one(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = rank_snapshot(snapshot)
    except Exception:
        # Never crash a test: an empty list is a valid answer.
        ranked = []
    text = json.dumps({"ranked": ranked}) + "\n"
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(text)


def main(argv):
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    if len(argv) > 1:
        in_dir = argv[1]
    if len(argv) > 2:
        out_dir = argv[2]
    if os.path.isfile(in_dir):
        stem = os.path.basename(in_dir)
        stem = stem[:-3] if stem.endswith(".in") else stem
        if os.path.isfile(out_dir):
            process_one(in_dir, out_dir)
        else:
            os.makedirs(out_dir, exist_ok=True)
            process_one(in_dir, os.path.join(out_dir, stem + ".out"))
        return 0
    try:
        names = sorted(fn for fn in os.listdir(in_dir)
                       if fn.endswith(".in"))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        process_one(os.path.join(in_dir, name),
                    os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
