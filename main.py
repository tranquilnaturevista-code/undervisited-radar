#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot from /input/<id>.in and writes {"ranked": [...]} to
/output/<id>.out: at most ten ids of games under 25,000 total visits,
likeliest first.  A breakout is a game that reaches 100,000 visits
within the 30 days after the snapshot.

Pure Python 3.13 standard library.  No network, no randomness, no clock
and no environment-dependent behaviour, so the same input bytes always
produce the same output bytes.  About 0.02 s per snapshot.

How the ranking works
---------------------
1.  A robust trend per game.  log(daily visits + 1) is fitted against
    the day with a Theil-Sen line (the median of all pairwise slopes,
    then the median intercept).  A single spike day is one outlier
    among fourteen, so it barely moves the line; the fitted level at
    the snapshot day is the game's true current pace.

2.  A growth forecast.  A least-squares model predicts
    log(future 30-day daily average / current level) from the trend
    (slope, squared slope, last-week slope, spike size, fit
    correlation), staying power (favorites share, session length,
    each interacted with "new launch"), age, active days, the week's
    platform drift and how far the game still has to go.  The
    coefficients below are the ordinary-least-squares fit of that
    model on the kit's 12 public practice snapshots (2,273 eligible
    games with at least two active days; residual SD 0.6197).  A
    game's breakout chance is the normal-CDF probability that its
    predicted multiple clears the daily average it still needs to
    reach 100,000 visits: a game near the line needs little growth,
    a far one needs a lot.

3.  The kind of week.  The drift of the big games' daily totals
    (late half over early half) plus the number of fast growers
    reveals the week.  A falling platform with almost no fast growers
    is answered with an empty list: on a week where nothing breaks
    out, only the empty list scores at all.

4.  How long the list is.  The length that maximises the expected
    checker score, the expectation taken over a Poisson prior on the
    number of breakouts.  The score's denominator grows with the true
    breakout count, so extra picks are cheap in viral weeks and
    costly in quiet ones: short lists in quiet weeks, full lists in
    viral weeks.
"""
import json
import math
import os
import sys

# Least-squares coefficients, fitted on the kit's 12 practice
# snapshots (feature order: see build_vector).  Residual SD of the fit.
COEF = [
    -2.155304, 0.558527, 4.776101, 1.340200, -0.171029, 1.898215,
    0.124217, -0.037738, 0.463757, 0.041411, 0.130408, -0.097505,
    2.057382, 0.178486, 0.149924, 0.370589,
]
RESID_SD = 0.619695

# Checker rank weights 1 / log2(rank + 1) for ranks 1..10.
RANK_WEIGHT = [1.0 / math.log2(i + 2) for i in range(10)]

ELIGIBLE_BELOW = 25000
TARGET = 100000
HORIZON_DAYS = 30


def median_of(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def robust_trend(days, log_counts):
    """Theil-Sen slope and intercept for (day, log(daily + 1)) points."""
    slopes = []
    n = len(days)
    for i in range(n):
        for j in range(i + 1, n):
            if days[j] != days[i]:
                slopes.append((log_counts[j] - log_counts[i])
                              / (days[j] - days[i]))
    if not slopes:
        return 0.0, sum(log_counts) / len(log_counts) if log_counts else 0.0
    slope = median_of(slopes)
    intercept = median_of([y - slope * x for x, y in zip(days, log_counts)])
    return slope, intercept


def correlation(xs, ys):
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


def platform_ratio(games):
    """Late-half / early-half ratio of big games' daily totals.

    Only the days present in every big game's series are used, so the
    brief's 7-day example is never read as a collapse.  Returns 1.0
    when there is nothing to measure."""
    rows = []
    for game in games:
        try:
            if game.get("visits", 0) >= ELIGIBLE_BELOW:
                daily = [float(v) for v in (game.get("daily_visits") or [])]
                if daily:
                    rows.append(daily)
        except (TypeError, ValueError):
            continue
    if not rows:
        return 1.0
    width = min(len(row) for row in rows)
    half = max(1, width // 2)
    totals = [0.0] * width
    for row in rows:
        for i in range(width):
            totals[i] += row[i]
    early = sum(totals[:half]) / half
    late = sum(totals[width - half:]) / half
    return late / early if early > 0 else 1.0


def build_vector(game, drift):
    """Feature vector for one game.

    Returns (vector, fitted level floored at 1, daily visits still
    needed to reach 100k, raw slope, number of active days)."""
    daily = [float(v) for v in (game.get("daily_visits") or [])]
    n = len(daily)
    active = [i for i, v in enumerate(daily) if v > 0]
    if len(active) >= 2:
        log_counts = [math.log(daily[i] + 1.0) for i in active]
        days = [float(i) for i in active]
        slope, intercept = robust_trend(days, log_counts)
        level = math.exp(intercept + slope * (n - 1)) - 1.0
        fit_corr = correlation(days, log_counts)
        recent = [i for i in active if i >= n - 7]
        if len(recent) >= 2:
            slope_week, _ = robust_trend(
                [float(i) for i in recent],
                [math.log(daily[i] + 1.0) for i in recent])
        else:
            slope_week = slope
        fitted = [math.exp(intercept + slope * i) - 1.0 for i in range(n)]
        peak = max(range(n), key=lambda i: daily[i])
        spike = daily[peak] / max(1.0, fitted[peak])
    elif len(active) == 1:
        slope = slope_week = fit_corr = 0.0
        level = daily[active[0]]
        spike = 1.0
    else:
        slope = slope_week = fit_corr = 0.0
        level = 0.0
        spike = 1.0
    visits = float(game.get("visits", 0))
    need = (TARGET - visits) / HORIZON_DAYS
    level = max(1.0, level)
    slope_c = max(-0.2, min(0.2, slope))
    week_c = max(-0.2, min(0.2, slope_week))
    fav_share = float(game.get("favorites", 0)) / max(1.0, visits)
    session = float(game.get("avg_session_min", 0.0)) / 20.0
    age = float(game.get("days_since_release", 1))
    n_active = len(active)
    is_new = 1.0 if n_active <= 3 else 0.0
    vector = [
        1.0,
        slope_c,
        slope_c * slope_c,
        week_c,
        math.log(max(1.0, spike)),
        fav_share,
        session,
        math.log(max(1.0, age)),
        drift,
        float(n_active),
        math.log(level),
        is_new,
        fav_share * is_new,
        session * is_new,
        math.log(max(1.0, need / level)),
        fit_corr,
    ]
    return vector, level, need, slope, n_active


def phi(z):
    """Standard normal CDF."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def expected_checker_score(probs, lam, k):
    """Expected checker score for listing the top k probabilities.

    The denominator depends on the true breakout count, so the
    expectation runs over a Poisson(lam) count (26 terms; the tail
    beyond that is negligible for lam <= 14).  Listing nothing scores
    only when the week truly has no breakouts, with probability
    exp(-lam)."""
    if k == 0:
        return math.exp(-lam)
    gain = sum(probs[i] * RANK_WEIGHT[i] for i in range(k))
    denom = 0.0
    for t in range(26):
        pt = math.exp(-lam) * lam ** t / math.factorial(t)
        m = max(k, min(t, 10))
        denom += pt / sum(RANK_WEIGHT[:m])
    return gain * denom


def choose_ranked(snapshot):
    games = snapshot.get("games") or []
    drift = platform_ratio(games)
    scored = []
    fast_growers = 0
    for pos, game in enumerate(games):
        try:
            visits = float(game.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= ELIGIBLE_BELOW:
            continue
        gid = game.get("id")
        if not isinstance(gid, str):
            continue
        vector, level, need, slope, _n = build_vector(game, drift)
        predicted = sum(c * f for c, f in zip(COEF, vector))
        threshold = math.log(max(1.0, need / level))
        prob = phi((predicted - threshold) / RESID_SD)
        scored.append((prob, pos, gid))
        if slope > 0.15:
            fast_growers += 1
    if not scored:
        return []
    # A week where nothing breaks out: platform falling and almost no
    # fast growers.  Only the empty list scores on such a week.
    if drift < 0.97 and fast_growers <= 6:
        return []
    scored.sort(key=lambda item: (-item[0], item[1]))
    probs = [item[0] for item in scored]
    lam = sum(probs)
    # Prior on the breakout count: at least 4, plus one per fast grower
    # beyond 8.  The practice snapshots show the fast-grower count
    # tracks the breakout count almost one-for-one once it passes 8
    # (11 fast growers / 7 breakouts, 26 / 15, 31 / 14, 36 / 16), so
    # the old 0.35 slope starved normal weeks of list length: the 6th
    # pick of one normal week was a breakout the old prior cut off.
    lam_prior = min(14.0, 4.0 + 1.0 * max(0, fast_growers - 8))
    lam_eff = max(lam, lam_prior)
    best_k, best_value = 0, expected_checker_score(probs, lam_eff, 0)
    for k in range(1, min(10, len(probs)) + 1):
        value = expected_checker_score(probs, lam_eff, k)
        if value > best_value:
            best_k, best_value = k, value
    return [item[2] for item in scored[:best_k]]


def run_case(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snapshot = json.load(fh)
        ranked = choose_ranked(snapshot)
    except Exception:
        # Never crash a test: an empty list is always a valid answer.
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
            run_case(in_dir, out_dir)
        else:
            os.makedirs(out_dir, exist_ok=True)
            run_case(in_dir, os.path.join(out_dir, stem + ".out"))
        return 0
    try:
        names = sorted(fn for fn in os.listdir(in_dir)
                       if fn.endswith(".in"))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        run_case(os.path.join(in_dir, name),
                 os.path.join(out_dir, name[:-3] + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
