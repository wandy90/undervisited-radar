#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads a snapshot from the input directory (one JSON object per <id>.in file:
{"snapshot_date": ..., "games": [...]}) and writes {"ranked": [...]} to the
output directory, listing up to 10 games with visits < 25000 that are most
likely to reach 100,000 total visits within 30 days.

Method
------
The snapshots come from a simulator with four week kinds (quiet, normal,
viral, and no-breakout weeks), each with a known breakout-count range.
Breakouts are fast growers with staying power, which shows noisily in the
favorites share and the average session length; spiky and fading games
essentially never break out, and no-breakout weeks separate cleanly on the
drift of the established (already large) games.

The model blends two gradient-boosted tree ensembles over ~30 per-game
features (a large one trained on simulated weeks from a re-implementation
of the described generator, a smaller one trained on the published
practice snapshots), classifies the week kind with a logistic model over
week-level aggregates, and then chooses how many games to list by
maximizing the expected contest score under a Poisson-binomial breakout
count distribution reweighted by the kinds' known count ranges - so a
week that looks like a no-breakout week gets an empty list, which is the
only answer that scores there.

Pure Python 3 standard library. Deterministic: no randomness, no clock,
no network. Fitted parameters live in model_data.py (plain text data).
"""

import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import model_data as md

ELIGIBLE_MAX = 25000
TARGET = 100000
MAX_PICKS = 10
RANK_W = [1.0 / math.log2(i + 2) for i in range(MAX_PICKS)]
DENOM = []
_acc = 0.0
for _w in RANK_W:
    _acc += _w
    DENOM.append(_acc)
KMAX = 40


# ---------------------------------------------------------------- features

def _rel_slope(tot):
    """Slope of a daily-total series relative to its mean (per day)."""
    n = len(tot)
    if n < 2 or sum(tot) <= 0:
        return 0.0
    mx = (n - 1) / 2
    num = sum((i - mx) * x for i, x in enumerate(tot))
    den = sum((i - mx) ** 2 for i in range(n))
    return num / den / (sum(tot) / n)


def _log_slope(dv):
    """Least-squares slope of log1p(daily visits) over the window."""
    n = len(dv)
    if n < 2:
        return 0.0
    ys = [math.log1p(v) for v in dv]
    mx = (n - 1) / 2
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def _project(last3, g, days=30):
    """Total visits over the next `days` days if the daily rate starts at
    last3 and compounds at log-rate g (capped)."""
    if g <= 0:
        return last3 * days
    gg = min(g, 0.35)
    return last3 * sum(math.exp(gg * t) for t in range(1, days + 1))


def _week_stats(games):
    """Week-level aggregates. Returns (short, full): short holds the four
    aggregates repeated as per-game features, full the eight classifier
    inputs."""
    nd = len(games[0]["daily_visits"]) if games else 14
    est = [g for g in games if g["visits"] >= ELIGIBLE_MAX]
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]
    tot_all = [sum(g["daily_visits"][d] for g in games) for d in range(nd)]
    tot_est = [sum(g["daily_visits"][d] for g in est) for d in range(nd)] if est else [0] * nd
    tot_elig = [sum(g["daily_visits"][d] for g in elig) for d in range(nd)] if elig else [0] * nd
    slopes = sorted(_log_slope(g["daily_visits"]) for g in elig)
    med_slope = slopes[len(slopes) // 2] if slopes else 0.0
    frac_grow = sum(1 for s in slopes if s > 0.04) / len(slopes) if slopes else 0.0
    fav_games = [g for g in elig if g["visits"] > 0]
    mean_fav = (sum(g["favorites"] / g["visits"] for g in fav_games) / len(fav_games)) if fav_games else 0.0
    short = [_rel_slope(tot_est), _rel_slope(tot_elig), frac_grow, med_slope]
    full = short + [_rel_slope(tot_all), math.log1p(sum(tot_elig[-3:]) / 3),
                    mean_fav, len(elig) / 300.0]
    return short, full


def _game_row(g, wk, pct):
    dv = g["daily_visits"] or [0]
    n = len(dv)
    visits = g["visits"]
    last1 = dv[-1]
    last3 = sum(dv[-3:]) / 3
    last7 = sum(dv[-7:]) / 7
    first7 = sum(dv[:7]) / 7
    first3 = sum(dv[:3]) / 3
    slope = _log_slope(dv)
    slope7 = _log_slope(dv[-7:])
    slope_first = _log_slope(dv[:max(2, n - 7)]) if n > 8 else slope
    fav = g["favorites"] / visits if visits > 0 else 0.0
    sess = g["avg_session_min"]
    peak = max(dv)
    peak_pos = (dv.index(peak) / (n - 1)) if n > 1 else 0.0
    mean_dv = sum(dv) / n
    var = sum((x - mean_dv) ** 2 for x in dv) / n
    cv = math.sqrt(var) / mean_dv if mean_dv > 0 else 0.0
    need = max(TARGET - visits, 0)
    req = need / 30
    gcap = min(max(slope, -0.05), 0.35)
    proj_full = _project(last3, gcap)
    proj_half = _project(last3, gcap / 2)
    proj_decay = 0.0
    for t in range(1, 31):
        proj_decay += last3 * math.exp(min(gcap * t * (0.93 ** t), 3.0))
    return [
        math.log1p(visits),                     # log visits
        math.log1p(last3),                      # log mean of last 3 days
        math.log1p(last7),                      # log mean of last 7 days
        math.log1p(last1),                      # log last day
        math.log1p(first7),                     # log mean of first 7 days
        slope,                                  # log slope, whole window
        slope7,                                 # log slope, last 7 days
        slope7 - slope_first,                   # acceleration
        math.log((last3 + 1) / (first3 + 1)),   # recent vs early level
        fav,                                    # favorites share
        math.log1p(g["favorites"]),             # log favorites
        sess,                                   # avg session minutes
        sess * fav * 10.0,                      # session x favorites share
        math.log1p(g["days_since_release"]),    # log age
        sum(1 for v in dv if v > 0),            # active days
        sum(1 for v in dv if v == 0) / n,       # zero-day fraction
        math.log((peak + 1) / (last3 + 1)),     # peak vs recent level
        peak_pos,                               # where the peak sits
        cv,                                     # coefficient of variation
        last1 / max(sum(dv), 1),                # last day share of window
        math.log((req + 1) / (last3 + 1)),      # required growth multiple
        math.log((visits + 30 * last3 + 1) / TARGET),   # flat projection margin
        math.log((visits + proj_full + 1) / TARGET),    # full-growth margin
        math.log((visits + proj_half + 1) / TARGET),    # half-growth margin
        math.log((visits + proj_decay + 1) / TARGET),   # decaying-growth margin
        pct[0],                                 # percentile of last3 in week
        pct[1],                                 # percentile of slope in week
        pct[2],                                 # percentile of projection in week
        visits / ELIGIBLE_MAX,                  # visits vs eligibility cap
        wk[0],                                  # week: established drift
        wk[1],                                  # week: eligible drift
        wk[2],                                  # week: fraction growing
        wk[3],                                  # week: median slope
    ]


def _snapshot_rows(games):
    wk_short, wk_full = _week_stats(games)
    elig = [g for g in games if g["visits"] < ELIGIBLE_MAX]

    def pcts(vals):
        order = sorted(range(len(vals)), key=lambda i: vals[i])
        out = [0.0] * len(vals)
        for rank, i in enumerate(order):
            out[i] = rank / max(1, len(vals) - 1)
        return out

    last3s = [sum(g["daily_visits"][-3:]) / 3 if g["daily_visits"] else 0.0 for g in elig]
    slopes = [_log_slope(g["daily_visits"]) if g["daily_visits"] else 0.0 for g in elig]
    projs = []
    for g in elig:
        dv = g["daily_visits"] or [0]
        last3 = sum(dv[-3:]) / 3
        s = min(max(_log_slope(dv), -0.05), 0.35)
        projs.append(g["visits"] + _project(last3, s / 2))
    p1, p2, p3 = pcts(last3s), pcts(slopes), pcts(projs)
    rows = [_game_row(g, wk_short, (p1[i], p2[i], p3[i])) for i, g in enumerate(elig)]
    return rows, elig, wk_full


# ------------------------------------------------------------------- model

def _gbm_raw(base, trees, row):
    """Base log-odds plus the sum of leaf values over all trees."""
    total = base
    for feat, thr, left, right, val in trees:
        node = 0
        while feat[node] >= 0:
            node = left[node] if row[feat[node]] <= thr[node] else right[node]
        total += val[node]
    return total


def _sigmoid(x):
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def _kind_posterior(wk_full):
    z = []
    for c in range(4):
        s = md.CLF_B[c]
        for j, x in enumerate(wk_full):
            s += (x - md.CLF_MEAN[j]) / md.CLF_STD[j] * md.CLF_W[j][c]
        z.append(s)
    m = max(z)
    e = [math.exp(v - m) for v in z]
    tot = sum(e)
    # Flatten the posterior slightly (temperature 0.8): the classifier can
    # be overconfident on weeks unlike the training snapshots, and its
    # posterior drives both the calibration target and the count prior.
    # Leave-one-out validation: flattening is score-neutral, while
    # sharpening (temperature 1.25) degrades the mean score.
    post = [(v / tot) ** 0.8 for v in e]
    tot = sum(post)
    return [v / tot for v in post]


# ------------------------------------------------------------------ policy

def _calibrate(probs, target):
    """Scale probabilities (rank-preserving) toward a total matching the
    kind-posterior expected breakout count, tempered in log space with
    the model's own implied total (weight 0.35 on the kind target, 0.65
    on the model total) and with the scale clamped to [0.5, 2.2], so a
    wrong kind read cannot fully override the per-game evidence. The
    asymmetric weighting leans on the per-game evidence: leave-one-out
    validation showed the reverse weighting (0.65 on the kind target)
    degrades the mean score, while this direction is neutral."""
    s0 = sum(probs)
    if s0 <= 0:
        return [min(max(p, 0.0), 0.98) for p in probs]
    if target > 0:
        target = math.exp(0.35 * math.log(max(target, 0.02))
                          + 0.65 * math.log(max(s0, 0.02)))
    else:
        target = s0
    if abs(s0 - target) < 1e-9:
        return list(probs)
    lo, hi = 0.5, 2.2
    if sum(min(p * hi, 0.98) for p in probs) < target:
        f = hi
    elif sum(min(p * lo, 0.98) for p in probs) > target:
        f = lo
    else:
        for _ in range(50):
            mid = (lo + hi) / 2
            if sum(min(p * mid, 0.98) for p in probs) < target:
                lo = mid
            else:
                hi = mid
        f = (lo + hi) / 2
    return [min(p * f, 0.98) for p in probs]


def _count_distribution(probs, kind_post):
    """P(K = k) for the week's breakout count: Poisson-binomial over the
    per-game probabilities, reweighted by the kinds' count priors."""
    pb = [1.0]
    for p in probs:
        p = min(max(p, 0.0), 1.0)
        nxt = [0.0] * (len(pb) + 1)
        for k, v in enumerate(pb):
            nxt[k] += v * (1 - p)
            nxt[k + 1] += v * p
        pb = nxt[:KMAX + 1]
    out = []
    for k in range(len(pb)):
        r = 0.0
        for c in range(4):
            pc = md.COUNT_PRIOR[c]
            r += kind_post[c] * (pc[k] if k < len(pc) else 0.0)
        out.append(pb[k] * r)
    tot = sum(out)
    if tot <= 0:
        return pb
    return [v / tot for v in out]


def _choose_picks(ids, probs, kind_post):
    means = [sum(k * v for k, v in enumerate(pc)) for pc in md.COUNT_PRIOR]
    target = sum(kind_post[c] * means[c] for c in range(4))
    probs = _calibrate(probs, max(target, 0.02))
    order = sorted(range(len(ids)), key=lambda i: (-probs[i], ids[i]))
    sids = [ids[i] for i in order]
    sprobs = [probs[i] for i in order]
    pdist = _count_distribution(probs, kind_post)
    top = min(MAX_PICKS, len(sprobs))
    best_m, best_e = 0, pdist[0] if pdist else 0.0
    gain = 0.0
    for m in range(1, top + 1):
        gain += RANK_W[m - 1] * sprobs[m - 1]
        inv = 0.0
        for k, pk in enumerate(pdist):
            if pk > 0:
                inv += pk / DENOM[max(m, min(k, MAX_PICKS)) - 1]
        e = gain * inv
        if e > best_e + 1e-12:
            best_m, best_e = m, e
    return sids[:best_m]


def rank_snapshot(games):
    rows, elig, wk_full = _snapshot_rows(games)
    if not elig:
        return []
    probs = []
    for row in rows:
        p_sim = _sigmoid(_gbm_raw(md.SIM_BASE, md.SIM_TREES, row))
        p_prac = _sigmoid(_gbm_raw(md.PRAC_BASE, md.PRAC_TREES, row))
        probs.append((1.0 - md.W_PRAC) * p_sim + md.W_PRAC * p_prac)
    post = _kind_posterior(wk_full)
    return _choose_picks([g["id"] for g in elig], probs, post)


# --------------------------------------------------------------------- i/o

def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(in_dir)):
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as f:
            snap = json.load(f)
        games = snap["games"] if isinstance(snap, dict) else snap
        ranked = rank_snapshot(games)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"ranked": ranked}, f)
            f.write("\n")


if __name__ == "__main__":
    main()
