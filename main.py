#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from $MAKEFUN_INPUT_DIR (or /input) and writes a
ranked shortlist {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (or /output),
one <id>.out per <id>.in found. Pure stdlib, deterministic, no network.

Method (fitted offline on the kit's 12 public practice snapshots, whose
30-day outcomes are known; 2,325 eligible games, 68 breakouts):
  Ensemble of 4 rankers, averaged by normalised rank, weights 0.4/0.3/0.15/0.15:
  1. Logistic P(breakout) on 17 robust features (median-based levels, so a
     one-day spike cannot fake a run-rate), L2=3.
  2. OLS on log(30-day future visits) -> P(visits + future >= 100k),
     residual sigma 0.636.
  3. h1 = median(last 3 active days) x (1 + trend).
  4. h4 = the same level projected 30 days forward at recent growth
     (grow ~10 days, then flat) / visits still needed.
  List length maximises the expected DCG score. The denominator uses the
  count of games the logistic model calls confident (P >= 0.25) as the
  expected breakout count: the raw sum of P overestimates it (the model is
  overconfident on quiet weeks), which made the list too long and pushed
  real breakouts down. A week-level gate outputs [] only when all three
  platform-drift signals are below their midpoints (a week where nothing
  broke out scores 1 for [] and 0 for any pick); the gate only applies to
  14-day series (the brief's 7-day example has no second week to compare).
"""
import json
import math
import os

# --- fitted constants (from the 12 practice snapshots) ---------------------
# Feature standardisation (mean / sd over the 2,325 eligible training games).
MU = [4.699264, 4.576187, 0.156340, 0.096129, 0.677940, 0.052467, 13.898710,
      3.651685, 0.143656, 8.060291, 8.045785, -3.377267, 0.839667, 0.007530,
      1.921333, 0.028174, 0.852258]
SD = [1.531144, 1.469094, 0.783927, 0.528717, 0.802604, 0.029847, 7.748136,
      1.480906, 0.350740, 1.314990, 0.071477, 1.604905, 2.087275, 0.021821,
      5.513690, 0.442465, 0.287697]
# Logistic regression (L2=3): intercept + 17 weights.
LG_W0 = -6.064571
LG_W = [0.558186, 0.570548, 1.062899, 0.899323, -1.204516, 0.440445, 0.241089,
        -0.237889, 0.180227, 0.149546, 0.032332, 0.537520, -0.029764, 0.022422,
        0.123488, 0.740977, 0.173572]
# OLS on log(30-day future visits): intercept + 17 weights, residual sigma.
OLS_B0 = 8.008203
OLS_B = [-1.082181, 1.554290, 0.627415, 0.312781, -0.376888, 0.050704, 0.046591,
         -0.146407, 0.421527, 0.016741, 0.066342, 1.012098, -0.462636, 0.063419,
         0.104905, 0.295652, 0.276110]
OLS_SIGMA = 0.635699
# Ensemble weights: logistic, OLS, h1, h4.
ENS_W = (0.4, 0.3, 0.15, 0.15)
# Week-gate midpoints (none-weeks below, breakout weeks above, on practice).
GATE = (1.075, 0.95, 1.09)
# Confidence threshold for the expected-breakout count in choose_k.
CONF_P = 0.25


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def active_days(g):
    """Daily visits since release (zeros before release are dropped)."""
    d = g["daily_visits"]
    a = g["days_since_release"]
    act = d[max(0, 14 - a):] if a < 14 else list(d)
    return act if act else [0]


def features(g):
    """17 robust features for one game record (see module docstring)."""
    d = g["daily_visits"]
    v = g["visits"]
    f = g["favorites"]
    s = g["avg_session_min"]
    a = g["days_since_release"]
    act = active_days(g)
    l3 = median(act[-3:])
    f3 = median(act[:3])
    half = max(1, len(act) // 2)
    w1 = median(act[:half])
    w2 = median(act[half:] or act)
    med = median(act)
    last = act[-1]
    mx = max(act)
    need = max(100000 - v, 1) / 30.0
    is_new = 1.0 if a <= 5 else 0.0
    fav = f / max(v, 1)
    lg_l3 = math.log1p(l3)
    return [
        lg_l3,
        math.log1p(med),
        math.log(max(l3 / max(f3, 1.0), 1e-6)),
        math.log(max(w2 / max(w1, 1.0), 1e-6)),
        math.log(max(mx / max(med, 1.0), 1e-6)),
        fav,
        s,
        math.log1p(a),
        is_new,
        math.log1p(v),
        math.log(need),
        math.log(max(l3 / max(need, 1.0), 1e-6)),
        is_new * lg_l3,
        is_new * fav,
        is_new * s,
        math.log(max(last / max(l3, 1.0), 1e-6)),
        len(act) / 14.0,
    ]


def norm_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def platform_signals(games):
    """Week-level drift: (platform w2/w1, median per-game w2/w1, platform l3/f3)."""
    tot1 = tot2 = 0.0
    f3 = l3 = 0.0
    ratios = []
    for g in games:
        d = g["daily_visits"]
        tot1 += sum(d[:7])
        tot2 += sum(d[7:14])
        f3 += sum(d[:3])
        l3 += sum(d[11:14])
        a = sum(d[:7])
        b = sum(d[7:14])
        ratios.append(b / a if a > 0 else (1.0 if b == 0 else 5.0))
    plat = tot2 / tot1 if tot1 > 0 else 1.0
    plat_l3f3 = l3 / f3 if f3 > 0 else 1.0
    return plat, median(ratios), plat_l3f3


def norm_rank(vals):
    """Normalised rank in (0, 1]: 1.0 for the largest value."""
    n = len(vals)
    order = sorted(range(n), key=lambda i: vals[i])
    r = [0.0] * n
    for rank, i in enumerate(order):
        r[i] = (rank + 1) / n
    return r


def choose_k(p_log, order):
    """List length (1..10) maximising the expected DCG score.

    The denominator uses the count of confident picks (P >= CONF_P) as the
    expected breakout count, not the raw sum of P: the model is overconfident
    on quiet weeks, and the inflated sum made the list too long (a longer
    list only dilutes the score once it passes the true breakout count).
    Never returns 0: only the week gate may produce an empty list (the
    brief's example has a single eligible game and must be answered).
    """
    n = len(order)
    bhat = sum(1 for p in p_log if p >= CONF_P)
    wts = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_s = 1, -1.0
    for k in range(1, min(10, n) + 1):
        num = sum(p_log[order[i]] * wts[i] for i in range(k))
        den = sum(wts[:max(k, bhat)])
        s = num / den if den > 0 else 0.0
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def rank_snapshot(snap):
    """Return the ordered list of picked game ids for one snapshot."""
    games = snap["games"]
    elig = [g for g in games if g["visits"] < 25000]
    n = len(elig)
    if n == 0:
        return []
    # Week gate: a week where nothing broke out scores 1 for [] and 0 for
    # any pick. Only meaningful on a 14-day series.
    if len(games[0]["daily_visits"]) == 14:
        plat, med_r, plat_l3f3 = platform_signals(games)
        if plat < GATE[0] and med_r < GATE[1] and plat_l3f3 < GATE[2]:
            return []
    # Standardised features.
    z = []
    for g in elig:
        f = features(g)
        z.append([(f[j] - MU[j]) / SD[j] for j in range(17)])
    # Ranker 1: logistic P(breakout).
    p_log = []
    for i in range(n):
        t = LG_W0 + sum(LG_W[j] * z[i][j] for j in range(17))
        p_log.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, t)))))
    # Ranker 2: OLS P(visits + 30-day future >= 100k).
    p_ols = []
    for i in range(n):
        pred = OLS_B0 + sum(OLS_B[j] * z[i][j] for j in range(17))
        need = math.log(max(100000 - elig[i]["visits"], 1))
        p_ols.append(1.0 - norm_cdf((need - pred) / max(OLS_SIGMA, 1e-6)))
    # Ranker 3: h1 = median(last 3 active days) x (1 + trend).
    h1 = []
    for g in elig:
        act = active_days(g)
        l3 = median(act[-3:])
        f3 = median(act[:3])
        h1.append(l3 * (1.0 + min(l3 / max(f3, 1.0), 10.0)))
    # Ranker 4: h4 = 30-day projection at recent growth / visits still needed.
    h4 = []
    for g in elig:
        act = active_days(g)
        l3 = median(act[-3:])
        f3 = median(act[:3])
        grow = min(max(l3 / max(f3, 1.0), 0.0), 5.0)
        proj = 0.0
        lvl = l3
        for t in range(30):
            proj += lvl
            if t < 10 and grow > 1.0:
                lvl = lvl * (1.0 + (grow - 1.0) * 0.3)
        h4.append(proj / max(100000 - g["visits"], 1))
    # Ensemble by normalised rank.
    r1 = norm_rank(p_log)
    r2 = norm_rank(p_ols)
    r3 = norm_rank(h1)
    r4 = norm_rank(h4)
    a, b, c, d = ENS_W
    score = [a * r1[i] + b * r2[i] + c * r3[i] + d * r4[i] for i in range(n)]
    order = sorted(range(n), key=lambda i: (-score[i], elig[i]["id"]))
    k = choose_k(p_log, order)
    return [elig[order[i]]["id"] for i in range(k)]


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
