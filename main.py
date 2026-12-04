#!/usr/bin/env python3
"""Undervisited Radar: rank the Roblox games most likely to break out.

Reads one snapshot JSON from $MAKEFUN_INPUT_DIR (or /input) and writes a
ranked shortlist {"ranked": [...]} to $MAKEFUN_OUTPUT_DIR (or /output),
one <id>.out per <id>.in found. Pure stdlib, deterministic, no network.

Method (fitted offline on the kit's 12 public practice snapshots, whose
30-day outcomes are known; leave-one-snapshot-out mean checker score 0.64):
an ensemble of four rankers, averaged by normalised rank:
  1. logistic regression P(breakout) on 17 robust per-game features,
  2. OLS regression on log(30-day future visits), turned into
     P(visits + future >= 100,000) with the residual sigma,
  3. heuristic h1 = sustained level (median of last 3 active days) x (1 + trend),
  4. heuristic h4 = the same level projected 30 days forward at the recent
     growth rate (growth for ~10 days, then flat), divided by visits still
     needed to reach 100,000.
List length is chosen by maximising the expected DCG score given the
logistic model's expected number of breakouts. A week-level gate outputs
an empty list when the whole platform is cold (all three drift signals
below their midpoints): on a week where nothing broke out any pick scores
0, while an empty list scores 1. The gate is the ONLY way an empty list
is produced; the length rule never returns 0, because the brief's example
(a 2-game snapshot whose single eligible game is a clear grower) must be
answered with that game, not with an empty list.
"""
import json
import math
import os

# --------------------------------------------------------------------------
# Fitted coefficients (logistic regression and OLS, both fit on the 12
# public practice snapshots; features standardised with the means/scales
# below; the first weight of each list is the intercept).
# --------------------------------------------------------------------------
FEATS = ["log_med3", "spike3", "trend", "slope_sm", "growth", "favr", "sess",
         "log_age", "log_needed", "med3_over_needed", "is_new", "new_favr",
         "new_sess", "new_logmed3", "flat_qual", "launch_trend",
         "new_launch_trend"]

W_LOG = [-5.602048152705279, 1.5961940032806696, -0.41643973417904867,
         -0.7384815152697316, -0.046237020978392614, 1.071618952944672,
         0.7124128456751566, 0.3777417216678646, -0.567780133777383,
         0.01955424697121828, -0.11194944735302503, -0.18577234258665465,
         -0.07851605354855819, 0.22258871672407798, 0.015618697284390989,
         -0.3680894425539088, 0.3130005251255656, 0.21679016125674888]
MU_LOG = [4.699263752253698, 1.5804251834079663, 0.3505005009658773,
          0.016718316881114248, 0.1531020577972082, 0.052467210006016916,
          13.898709677419369, 3.5727746340272803, 8.045784775413802,
          0.09499926522690978, 0.14365591397849461, 0.007530336388102456,
          0.09606666666666666, 0.8396669728360877, 0.043391074788249114,
          1.3025784862513123, 0.0052230027042441795]
SD_LOG = [1.5311440225923072, 3.05718494479072, 2.097536549594448,
          0.13109954563426598, 0.7727844473432113, 0.029846974926636672,
          7.748135707201991, 1.5817431155028097, 0.07147674885333805,
          0.1496623272384245, 0.35074049147124814, 0.021821008098649133,
          0.2756844890287423, 2.0872749326272566, 0.042144981329111854,
          4.833012701894325, 0.15004827561653059]

W_OLS = [8.009469726074844, 1.4975875413133442, -0.14531867008479446,
         -0.5156480307593762, 0.07401214385107077, 0.28256343417080837,
         0.1287130711976926, 0.08902595759492275, -0.10700749677018663,
         -0.005757223071599649, -0.11229634282204043, 0.05229013670955497,
         0.02960797689067264, 0.11296910313781648, -0.19078603685772919,
         -0.10295997056001428, 0.3012060793186133, 0.14188020829269124]
MU_OLS = [4.699263752253698, 1.5804251834079663, 0.3505005009658773,
          0.016718316881114248, 0.1531020577972082, 0.052467210006016916,
          13.898709677419369, 3.5727746340272803, 8.045784775413802,
          0.09499926522690978, 0.14365591397849461, 0.007530336388102456,
          0.09606666666666666, 0.8396669728360877, 0.043391074788249114,
          1.3025784862513123, 0.0052230027042441795]
SD_OLS = [1.5311440225923072, 3.05718494479072, 2.097536549594448,
          0.13109954563426598, 0.7727844473432113, 0.029846974926636672,
          7.748135707201991, 1.5817431155028097, 0.07147674885333805,
          0.1496623272384245, 0.35074049147124814, 0.021821008098649133,
          0.2756844890287423, 2.0872749326272566, 0.042144981329111854,
          4.833012701894325, 0.15004827561653059]
SIG_OLS = 0.7080246339311457

# Ensemble weights (logistic, OLS, h1, h4) and the no-breakout gate's
# midpoints, all tuned by leave-one-snapshot-out validation on the 12
# practice snapshots.
W_ENS = (0.4, 0.3, 0.15, 0.15)
GATE_PLAT = 1.075
GATE_MED_R = 0.95
GATE_PLAT_L3F3 = 1.09


def median(a):
    a = sorted(a)
    n = len(a)
    return a[n // 2] if n % 2 else 0.5 * (a[n // 2 - 1] + a[n // 2])


def loglin_slope(vals):
    """Slope of log(daily+1) against day index (per-day log growth rate)."""
    n = len(vals)
    if n < 2:
        return 0.0
    ys = [math.log(x + 1) for x in vals]
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def features(g):
    """Robust per-game features, computed on the active window only.

    A game released fewer than 14 days before the snapshot has zeros for
    the days before its release, so the active window is the last
    min(age, len(daily)) days. Medians (not means) are used for levels so
    a single-day spike cannot masquerade as a sustained run-rate.
    """
    d = g["daily_visits"]
    age = g["days_since_release"]
    n_act = min(age, len(d))
    act = d[-n_act:] if n_act > 0 else d[:]
    while act and act[0] == 0 and len(act) > 1:
        act = act[1:]
    n = len(act)
    last3 = act[-3:]
    last5 = act[-5:]
    last7 = act[-7:]
    med3 = median(last3)
    med5 = median(last5)
    med7 = median(last7)
    m1 = act[-1]
    spike3 = max(last3) / max(med3, 1)
    spike7 = max(last7) / max(med7, 1)
    prev3 = act[-6:-3] if n >= 6 else act[:-3]
    med_prev = median(prev3) if prev3 else med3
    trend = (med3 - med_prev) / max(med_prev, 1)
    # 3-day rolling median, then its log-slope: growth with spikes removed.
    sm = []
    for i in range(len(act)):
        lo = max(0, i - 1)
        hi = min(len(act), i + 2)
        sm.append(median(act[lo:hi]))
    slope_sm = loglin_slope(sm[-7:])
    slope_all = loglin_slope(act)
    med_first = median(act[:3])
    growth = math.log((med3 + 1) / (med_first + 1))
    favr = g["favorites"] / max(g["visits"], 1)
    sess = g["avg_session_min"]
    visits = g["visits"]
    needed = (100000 - visits) / 30.0
    is_new = 1.0 if age <= 5 else 0.0
    # Launch trend: last active day vs first active day.
    launch_trend = ((act[-1] - act[0]) / max(act[0], 1)
                    if len(act) >= 2 else 0.0)
    return {
        "log_med3": math.log(med3 + 1),
        "log_med5": math.log(med5 + 1),
        "log_m1": math.log(m1 + 1),
        "spike3": spike3,
        "spike7": spike7,
        "trend": trend,
        "slope_sm": slope_sm,
        "slope_all": slope_all,
        "growth": growth,
        "favr": favr,
        "sess": sess,
        "log_age": math.log(age),
        "log_visits": math.log(visits + 1),
        "log_needed": math.log(needed),
        "med3_over_needed": med3 / max(needed, 1),
        "n_act": n,
        "age": age,
        "visits": visits,
        "med3": med3,
        "med5": med5,
        "is_new": is_new,
        "is_young": 1.0 if age <= 14 else 0.0,
        "new_favr": is_new * favr,
        "new_sess": is_new * (sess / 20.0),
        "new_logmed3": is_new * math.log(med3 + 1),
        "new_trend": is_new * trend,
        "flat_qual": favr * (sess / 20.0),
        "launch_trend": launch_trend,
        "new_launch_trend": is_new * launch_trend,
    }


def _linear(w, mu, sd, x):
    z = w[0]
    for wi, mui, sdi, xi in zip(w[1:], mu, sd, x):
        z += wi * (xi - mui) / sdi
    return z


def _sigmoid(z):
    if z > 30:
        return 1.0
    if z < -30:
        return 0.0
    return 1.0 / (1.0 + math.exp(-z))


def _ncdf(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def _h1(f):
    return f["med3"] * (1 + max(f["trend"], 0))


def _h4(f):
    g = max(min(f["slope_sm"], 0.25), -0.05)
    s = 0.0
    lvl = 1.0
    for t in range(1, 31):
        if t <= 10:
            lvl *= math.exp(g)
        s += lvl
    return f["med3"] * s / max((100000 - f["visits"]), 1)


def _norm_rank(scores):
    """Normalised rank: best game 1.0, worst 1/n. Ties break by game id."""
    order = sorted(scores, key=lambda gid: (-scores[gid], gid))
    n = len(order)
    return {gid: (n - i) / n for i, gid in enumerate(order)}


def _choose_k(pseudo_probs, that):
    """List length (always >= 1) maximising the expected DCG score.

    pseudo_probs are the combined rank scores in ranked order; `that` is
    the logistic model's expected number of breakouts. Mirrors the
    checker's DCG: a correct pick at rank i earns 1/log2(i+1), divided by
    the same weights summed over max(#picks, #breakouts) ranks. The empty
    list is never chosen here -- only the week gate below may return one.
    """
    wts = [1.0 / math.log2(i + 2) for i in range(10)]
    best_k, best_s = 1, -1.0
    for k in range(1, 11):
        if k > len(pseudo_probs):
            break
        num = sum(wts[i] * pseudo_probs[i] for i in range(k))
        den = sum(wts[j]
                  for j in range(max(k, min(int(round(that)), 10))))
        s = num / den
        if s > best_s:
            best_s, best_k = s, k
    return best_k


def week_signals(games):
    """Platform-wide drift signals (all games, eligible or not).

    plat: second-week total / first-week total of daily visits.
    med_r: median per-game second-week / first-week ratio (eligible games).
    plat_l3f3: last-3-days total / first-3-days total.
    On the practice snapshots the no-breakout weeks sit at
    plat<=1.061, med_r<=0.930, plat_l3f3<=1.045 while every breakout week
    is at plat>=1.088, med_r>=0.973, plat_l3f3>=1.138.
    """
    n_days = len(games[0]["daily_visits"]) if games else 0
    d1 = [0] * 14
    for g in games:
        for j, v in enumerate(g["daily_visits"]):
            if j < 14:
                d1[j] += v
    plat = sum(d1[7:]) / max(sum(d1[:7]), 1)
    plat_l3f3 = sum(d1[-3:]) / max(sum(d1[:3]), 1)
    rs = []
    for g in games:
        if g["visits"] >= 25000:
            continue
        w1 = sum(g["daily_visits"][:7])
        w2 = sum(g["daily_visits"][7:])
        if w1 > 0:
            rs.append(w2 / w1)
    med_r = median(rs) if rs else 0.0
    return plat, med_r, plat_l3f3, n_days


def rank_snapshot(snap):
    games = snap["games"]
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    feats = {g["id"]: features(g) for g in elig}
    # Ranker 1: logistic P(breakout).
    p_log = {}
    for gid, f in feats.items():
        x = [f[k] for k in FEATS]
        p_log[gid] = _sigmoid(_linear(W_LOG, MU_LOG, SD_LOG, x))
    # Ranker 2: OLS on log(30-day future visits) -> P(reach 100k).
    p_ols = {}
    for gid, f in feats.items():
        x = [f[k] for k in FEATS]
        mu_pred = _linear(W_OLS, MU_OLS, SD_OLS, x)
        need = math.log((100000 - f["visits"]) + 1)
        p_ols[gid] = _ncdf((mu_pred - need) / SIG_OLS)
    # Rankers 3-4: level x trend, and level projected 30 days forward.
    s_h1 = {gid: _h1(f) for gid, f in feats.items()}
    s_h4 = {gid: _h4(f) for gid, f in feats.items()}
    rl = _norm_rank(p_log)
    ro = _norm_rank(p_ols)
    r1 = _norm_rank(s_h1)
    r4 = _norm_rank(s_h4)
    w0, w1, w2, w3 = W_ENS
    comb = {gid: w0 * rl[gid] + w1 * ro[gid] + w2 * r1[gid] + w3 * r4[gid]
            for gid in feats}
    order = sorted(comb, key=lambda gid: (-comb[gid], gid))
    that = sum(p_log.values())
    k = _choose_k([comb[g] for g in order], that)
    k = min(k, len(order))
    picks = order[:k]
    # No-breakout gate: only when the snapshot has the full 14-day
    # series the gate was tuned on (the brief's example has 7 days and
    # its platform signals are meaningless, so the gate never fires there).
    plat, med_r, plat_l3f3, n_days = week_signals(games)
    if (n_days >= 14 and plat < GATE_PLAT and med_r < GATE_MED_R
            and plat_l3f3 < GATE_PLAT_L3F3):
        return []
    return picks


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    names = []
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap)
        out_name = name[:-3] + ".out"
        with open(os.path.join(out_dir, out_name), "w",
                  encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}))


if __name__ == "__main__":
    main()
