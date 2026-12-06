#!/usr/bin/env python3
"""Undervisited Radar V3 -- rank the next Roblox breakout.

Reads one snapshot ({"snapshot_date": ..., "games": [...]}) and writes
{"ranked": [...]} with at most 10 game ids under 25,000 visits.

Method (V3):
  1. Per game, a robust log-linear fit of log(daily+1) over the nonzero
     days: if the largest positive residual exceeds log 2, drop that one
     day and refit. Outputs slope, level (fitted daily visits at the
     last day, floored at 1), r2 (on the retained points) and nn (the
     number of nonzero days).
  2. Platform drift: the median over established games (visits >=
     25,000, 14 daily counts) of r7/e7, where r7 is the actual visits
     in the last 7 days and e7 the actual visits in the 7 days before
     them. 1.0 when no established game qualifies. Drift separates the
     kinds of week (quiet < 0.99, normal ~1.0, viral > 1.1, none < 0.89)
     and drives how many picks the list holds.
  3. Multiplier M: the regression logM ~ 1 + drift + log(fav_rate +
     0.005) + log(sess + 0.5) + slope + r2 + log(level) + age/30,
     ridge lambda 0.5, intercept unpenalised, fit on the 12 practice
     snapshots (445 rows; weights in weights.json next to this file).
     fav_rate is favorites / visits, and M is the average daily visits
     gained over the 30 days after the snapshot divided by level.
  4. Smooth growers are the games with nn >= 3, slope > 0.05 and
     r2 > 0.4 (age is ignored: a 2-4 day old game with a clean trend
     counts as smooth). Everything else eligible is a "new" game.
  5. Smooth games rank by level * Mhat; new games by
     favorites * log(avg_session_min + 1). Ties break by game id so the
     output is deterministic.
  6. List length adapts to drift (total at most 10). The thresholds sit
     in the middle of the gaps between week kinds measured on the 12
     practice snapshots (no-breakout 0.837-0.865, quiet 0.919-0.972,
     normal 0.999-1.031, viral 1.204-1.246), so a small drift error
     cannot flip the list length:
         drift < 0.89 : []                     (no-breakout week)
         drift < 0.99 : 3 smooth + 0 new       (quiet week)
         drift < 1.10 : 5 smooth + 1 new       (normal week)
         drift >= 1.10: 10 smooth + 0 new      (viral week)
     Only games under 25,000 visits are ever picked.

I/O: with no arguments (the grader's mode) the program scans
$MAKEFUN_INPUT_DIR (default /input) for one *.in file and writes
$MAKEFUN_OUTPUT_DIR/<id>.out (default /output). With arguments, for
local testing only: main.py <input> [output]. Paths to weights.json
resolve from this file's own directory, never from the working
directory. Standard library only; no randomness, no network.
"""

import json
import math
import os
import sys

# Fallback weights (the fit in weights.json, reproduced here only so a
# missing weights.json can never crash a run; weights.json wins).
FALLBACK_WEIGHTS = [
    -2.7976133236684273,
    2.0130928579761287,
    0.29003521064815113,
    0.29478713431986364,
    -1.5368091244524356,
    2.5519063823960297,
    -0.07097637973208658,
    -0.20011681564988104,
]

LOG2 = math.log(2.0)


def ols1(xs, ys):
    """Plain OLS for y ~ a + b*x; returns (a, b)."""
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx == 0.0:
        return my, 0.0
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    b = sxy / sxx
    return my - b * mx, b


def robust_fit(daily):
    """Robust log-linear fit of one game's daily visits.

    Returns {"slope", "level", "r2", "nn"} or None when fewer than two
    nonzero days exist.
    """
    pts = [(i, math.log(v + 1.0)) for i, v in enumerate(daily) if v > 0]
    nn = len(pts)
    if nn < 2:
        return None
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    a, b = ols1(xs, ys)
    res = [y - (a + b * x) for x, y in pts]
    worst = max(range(len(res)), key=lambda i: res[i])
    if res[worst] > LOG2:
        keep = [i for i in range(len(pts)) if i != worst]
        xs = [pts[i][0] for i in keep]
        ys = [pts[i][1] for i in keep]
        a, b = ols1(xs, ys)
    my = sum(ys) / len(ys)
    ss_tot = sum((y - my) ** 2 for y in ys)
    ss_res = sum((y - (a + b * x)) ** 2 for x, y in zip(xs, ys))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else 0.0
    level = max(1.0, math.exp(a + b * (len(daily) - 1)) - 1.0)
    return {"slope": b, "level": level, "r2": r2, "nn": nn}


def snapshot_drift(games):
    """Median r7/e7 over established games; 1.0 when uncomputable."""
    ratios = []
    for g in games:
        daily = g.get("daily_visits") or []
        if g.get("visits", 0) < 25000 or len(daily) < 14:
            continue
        e7 = float(sum(daily[-14:-7]))
        if e7 <= 0.0:
            continue
        ratios.append(float(sum(daily[-7:])) / e7)
    if not ratios:
        return 1.0
    ratios.sort()
    m = len(ratios)
    if m % 2:
        return ratios[m // 2]
    return 0.5 * (ratios[m // 2 - 1] + ratios[m // 2])


def load_weights():
    here = os.path.dirname(os.path.abspath(__file__))
    try:
        with open(os.path.join(here, "weights.json")) as f:
            data = json.load(f)
        w = data["weights"]
        if len(w) == 8:
            return [float(v) for v in w]
    except Exception:
        pass
    return list(FALLBACK_WEIGHTS)


def predict_mhat(w, drift, game, fit):
    fav_rate = game.get("favorites", 0) / max(1, game.get("visits", 0))
    sess = max(0.0, game.get("avg_session_min", 0))
    x = [
        1.0,
        drift,
        math.log(fav_rate + 0.005),
        math.log(sess + 0.5),
        fit["slope"],
        fit["r2"],
        math.log(fit["level"]),
        game.get("days_since_release", 0) / 30.0,
    ]
    dot = sum(wi * xi for wi, xi in zip(w, x))
    dot = max(-30.0, min(30.0, dot))
    return math.exp(dot)


def rank_snapshot(snapshot):
    games = snapshot.get("games") or []
    drift = snapshot_drift(games)
    w = load_weights()
    smooth = []  # (score, id)
    new = []     # (score, id)
    for g in games:
        visits = g.get("visits", 0)
        if visits >= 25000:
            continue
        gid = str(g.get("id"))
        fit = robust_fit(g.get("daily_visits") or [])
        if (fit is not None and fit["nn"] >= 3 and fit["slope"] > 0.05
                and fit["r2"] > 0.4):
            score = fit["level"] * predict_mhat(w, drift, g, fit)
            smooth.append((score, gid))
        else:
            # Guard: a negative session length would break the log.
            sess = max(0.0, g.get("avg_session_min", 0))
            score = g.get("favorites", 0) * math.log(sess + 1.0)
            new.append((score, gid))
    # Highest score first; ties break by id (deterministic).
    smooth.sort(key=lambda t: (-t[0], t[1]))
    new.sort(key=lambda t: (-t[0], t[1]))
    if drift < 0.89:
        n_smooth, n_new = 0, 0
    elif drift < 0.99:
        n_smooth, n_new = 3, 0
    elif drift < 1.10:
        n_smooth, n_new = 5, 1
    else:
        n_smooth, n_new = 10, 0
    picks = [gid for _, gid in smooth[:n_smooth]]
    picks += [gid for _, gid in new[:n_new]]
    return picks[:10]


def main(argv):
    if len(argv) >= 2:
        in_path = argv[1]
        if len(argv) >= 3:
            out_path = argv[2]
        else:
            base = in_path[:-3] if in_path.endswith(".in") else in_path
            out_path = base + ".out"
    else:
        in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
        out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
        try:
            names = sorted(n for n in os.listdir(in_dir)
                           if n.endswith(".in"))
        except OSError:
            return 0
        if not names:
            return 0
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join(out_dir, names[0][:-3] + ".out")
        os.makedirs(out_dir, exist_ok=True)
    with open(in_path) as f:
        snapshot = json.load(f)
    picks = rank_snapshot(snapshot)
    out_dir = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump({"ranked": picks}, f)
        f.write("\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
