#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to pass 100k visits.

Reads one snapshot JSON from <input>/<id>.in and writes {"ranked": [...]}
(max 10 eligible game ids, likeliest first) to <output>/<id>.out.
Pure standard library, deterministic: no randomness, no time, no network.

Method (fitted offline on the kit's 12 practice snapshots, 2325 games):
  1. Per game, a robust Theil-Sen fit of log(daily visits + 1) over its active
     days gives a growth slope and a current level that a one-day spike cannot
     distort (a spike day is a single outlier among 14 points).
  2. An OLS model predicts log(future 30-day daily average / current level)
     from slope, recent slope, spike size, favorites share, session length,
     age, week drift and new-launch interactions. A game's breakout chance is
     P(predicted multiple clears the visits it still needs) under the fitted
     residual spread -- so a game close to the 100k line needs less growth
     than a far one, and a fading spike scores near zero.
  3. Week type is read from the platform: the drift of established games'
     daily totals, and how many games grow fast. A week with falling drift
     and almost no fast growers is answered with an empty list (a no-breakout
     week only passes on an empty list); a viral week gets a full list of 10.
  4. List length maximises the expected checker score under a Poisson prior
     on the number of breakouts: short lists in quiet weeks (extra picks
     dilute the score), long lists in viral weeks.
"""
import json
import math
import os
import sys

# OLS coefficients fitted on the 12 public practice snapshots
# (features in the order built by _features below).
COEF = [
    -0.893384, 0.622922, 1.897242, 1.305509, -0.173792, 1.904017,
    0.125146, -0.057417, 0.508255, 0.039434, -0.022713, -0.134078,
    3.149129, 0.307749, 0.006730, 0.383746,
]
SD = 0.6348757413250996
W = [1.0 / math.log2(i + 2) for i in range(10)]  # rank weights of the score


def _median(vals):
    v = sorted(vals)
    m = len(v)
    if m == 0:
        return 0.0
    return v[m // 2] if m % 2 else 0.5 * (v[m // 2 - 1] + v[m // 2])


def _theil_sen(xs, ys):
    """Median pairwise slope and median intercept; robust to single outliers."""
    slopes = []
    n = len(xs)
    for i in range(n):
        for j in range(i + 1, n):
            if xs[j] != xs[i]:
                slopes.append((ys[j] - ys[i]) / (xs[j] - xs[i]))
    if not slopes:
        return 0.0, (sum(ys) / len(ys) if ys else 0.0)
    s = _median(slopes)
    return s, _median([y - s * x for x, y in zip(xs, ys)])


def _corr(xs, ys):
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


def _week_drift(games):
    """Late-half / early-half ratio of established games' daily totals.

    Uses only the days actually present (the brief's example has 7 daily
    counts, hidden snapshots have 14), so a short series never reads as a
    collapse.
    """
    big = []
    for g in games:
        try:
            if g.get("visits", 0) >= 25000:
                d = [float(v) for v in (g.get("daily_visits") or [])]
                if d:
                    big.append(d)
        except (TypeError, ValueError):
            continue
    if not big:
        return 1.0
    n = min(len(d) for d in big)
    half = max(1, n // 2)
    tot = [0.0] * n
    for d in big:
        for i in range(n):
            tot[i] += d[i]
    early = sum(tot[:half]) / half
    late = sum(tot[n - half:]) / half
    return late / early if early > 0 else 1.0


def _features(g, drift):
    """Robust trajectory features + OLS feature vector; returns (x, level, need, slope, nz)."""
    d = [float(v) for v in (g.get("daily_visits") or [])]
    n = len(d)
    act = [i for i, v in enumerate(d) if v > 0]
    if len(act) >= 2:
        ys = [math.log(d[i] + 1.0) for i in act]
        xs = [float(i) for i in act]
        s, b = _theil_sen(xs, ys)
        level = math.exp(b + s * (n - 1)) - 1.0
        r2 = _corr(xs, ys)
        act7 = [i for i in act if i >= n - 7]
        if len(act7) >= 2:
            s7, _ = _theil_sen([float(i) for i in act7],
                               [math.log(d[i] + 1.0) for i in act7])
        else:
            s7 = s
        fit = [math.exp(b + s * i) - 1.0 for i in range(n)]
        imax = max(range(n), key=lambda i: d[i])
        spike = d[imax] / max(1.0, fit[imax])
    elif len(act) == 1:
        s = 0.0
        level = d[act[0]]
        r2 = 0.0
        s7 = 0.0
        spike = 1.0
    else:
        s = 0.0
        level = 0.0
        r2 = 0.0
        s7 = 0.0
        spike = 1.0
    visits = float(g.get("visits", 0))
    need = (100000.0 - visits) / 30.0
    lvl = max(1.0, level)
    slope = max(-0.2, min(0.20, s))
    slope7 = max(-0.2, min(0.20, s7))
    favr = float(g.get("favorites", 0)) / max(1.0, visits)
    sess = float(g.get("avg_session_min", 0.0)) / 20.0
    age = float(g.get("days_since_release", 1))
    nz = len(act)
    is_new = 1.0 if nz <= 3 else 0.0
    x = [
        1.0,
        slope,
        slope * slope,
        slope7,
        math.log(max(1.0, spike)),
        favr,
        sess,
        math.log(max(1.0, age)),
        drift,
        float(nz),
        math.log(lvl),
        is_new,
        favr * is_new,
        sess * is_new,
        math.log(max(1.0, need / lvl)),
        r2,
    ]
    return x, lvl, need, s, nz


def _norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _expected_score(p, lam, k):
    """Expected checker score for listing the top k of ranked probs p."""
    if k == 0:
        return math.exp(-lam)
    gain = sum(p[i] * W[i] for i in range(k))
    total = 0.0
    for t in range(26):
        pt = math.exp(-lam) * lam ** t / math.factorial(t)
        m = max(k, min(t, 10))
        total += pt / sum(W[:m])
    return gain * total


def rank_snapshot(snap):
    games = snap.get("games") or []
    drift = _week_drift(games)
    scored = []
    strong = 0
    for idx, g in enumerate(games):
        try:
            visits = float(g.get("visits", 0))
        except (TypeError, ValueError):
            continue
        if visits >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        x, lvl, need, slope_raw, nz = _features(g, drift)
        pred = sum(c * v for c, v in zip(COEF, x))
        thr = math.log(max(1.0, need / lvl))
        p = _norm_cdf((pred - thr) / SD)
        scored.append((p, idx, gid))
        if slope_raw > 0.15:
            strong += 1
    if not scored:
        return []
    # No-breakout week: falling platform drift and almost no fast growers.
    if drift < 0.97 and strong <= 6:
        return []
    scored.sort(key=lambda t: (-t[0], t[1]))
    probs = [s[0] for s in scored]
    lam = sum(probs)
    lam_prior = min(14.0, 4.0 + 0.35 * max(0, strong - 8))
    lam_eff = max(lam, lam_prior)
    best_k, best_s = 0, _expected_score(probs, lam_eff, 0)
    for k in range(1, min(10, len(probs)) + 1):
        s = _expected_score(probs, lam_eff, k)
        if s > best_s:
            best_k, best_s = k, s
    return [s[2] for s in scored[:best_k]]


def _process_file(in_path, out_path):
    try:
        with open(in_path, "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        ranked = rank_snapshot(snap)
    except Exception:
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
            _process_file(in_dir, out_dir)
        else:
            os.makedirs(out_dir, exist_ok=True)
            _process_file(in_dir, os.path.join(out_dir, stem + ".out"))
        return 0
    try:
        names = sorted(fn for fn in os.listdir(in_dir) if fn.endswith(".in"))
    except OSError:
        return 0
    os.makedirs(out_dir, exist_ok=True)
    for fn in names:
        stem = fn[:-3]
        _process_file(os.path.join(in_dir, fn),
                      os.path.join(out_dir, stem + ".out"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
