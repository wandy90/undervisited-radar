#!/usr/bin/env python3
"""Undervisited Radar: rank the next Roblox breakout.

Reads one snapshot of game records from /input/<id>.in and writes a ranked
list of at most 10 eligible game ids (visits < 25,000) most likely to pass
100,000 visits within 30 days, to /output/<id>.out.

Method: a gradient-boosted tree ensemble scores every eligible game with a
breakout probability from features of its 14 daily counts (level, log-growth
slope, spike shape), its favorites share and session length (staying-power
proxies) and week-level platform features. A small logistic model estimates
the kind of week (quiet / normal / viral / no-breakout) from platform drift;
the number of picks then maximizes the expected contest score under a
Poisson-binomial distribution over the breakout count, reweighted by the
kinds' known breakout ranges - so a week that looks like a no-breakout week
gets an empty list, which is the only way to score on such a week.

Pure standard library, deterministic, no network.
"""
import json
import math
import os
import sys

# ---------------------------------------------------------------- features

W_RANK = [1.0 / math.log2(i + 1) for i in range(1, 11)]
D_CUM = [0.0] * 11
for _i in range(10):
    D_CUM[_i + 1] = D_CUM[_i] + W_RANK[_i]


def _slope(xs, ys):
    n = len(xs)
    if n < 2:
        return 0.0, 0.0
    xm = sum(xs) / n
    ym = sum(ys) / n
    den = sum((x - xm) ** 2 for x in xs)
    if den <= 0:
        return 0.0, 0.0
    b = sum((x - xm) * (y - ym) for x, y in zip(xs, ys)) / den
    if n > 2:
        resid = [y - (ym + b * (x - xm)) for x, y in zip(xs, ys)]
        mu = sum(resid) / n
        sd = math.sqrt(sum((r - mu) ** 2 for r in resid) / n)
    else:
        sd = 0.0
    return b, sd


def _week_features(games):
    L = len(games[0]["daily_visits"])

    def drift(sub):
        if not sub:
            return 1.0
        tot = [0.0] * L
        for g in sub:
            for i, v in enumerate(g["daily_visits"]):
                tot[i] += v
        k = min(3, L)
        head = sum(tot[:k]) / k
        tail = sum(tot[-k:]) / k
        return tail / max(head, 1.0)

    est = [g for g in games if g["visits"] >= 25000]
    elig = [g for g in games if g["visits"] < 25000]
    slopes = []
    for g in elig:
        dv = g["daily_visits"]
        act = [i for i, v in enumerate(dv) if v > 0]
        if len(act) >= 3:
            s, _ = _slope([float(i) for i in act], [math.log(dv[i]) for i in act])
            slopes.append(s)
    if slopes:
        smean = sum(slopes) / len(slopes)
        fracpos = sum(1 for s in slopes if s > 0.05) / len(slopes)
    else:
        smean, fracpos = 0.0, 0.0
    return {
        "drift_est": drift(est) if est else drift(games),
        "drift_all": drift(games),
        "elig_slope_mean": smean,
        "elig_frac_pos": fracpos,
        "n_elig": len(elig),
    }


def _game_features(g, wk):
    dv = [float(x) for x in g["daily_visits"]]
    L = len(dv)
    visits = float(g["visits"])
    last1 = dv[-1]
    last3 = sum(dv[-3:]) / len(dv[-3:])
    last7 = sum(dv[-7:]) / len(dv[-7:])
    mean_all = sum(dv) / L
    mx = max(dv) if dv else 0.0
    act = [i for i, v in enumerate(dv) if v > 0]
    active_days = len(act)
    lead_zeros = act[0] if act else L
    xs = [float(i) for i in act]
    ys = [math.log(dv[i]) for i in act]
    slope, resid = _slope(xs, ys)
    ract = [i for i in act if i >= L - 7]
    if len(ract) >= 2:
        slope_r, _ = _slope([float(i) for i in ract], [math.log(dv[i]) for i in ract])
    else:
        slope_r = slope
    peak_pos = (dv.index(mx) / (L - 1)) if L > 1 else 1.0
    need_day = max((100000.0 - visits) / 30.0, 1.0)
    fav_r = g["favorites"] / max(visits, 1.0)
    sess = float(g["avg_session_min"])

    def proj(a, cap=0.25):
        r = max(min(slope * a, cap), -0.05)
        if abs(r) < 1e-9:
            s = 30.0
        else:
            s = ((1 + r) ** 30 - 1) / r
        return visits + last3 * s

    return [
        math.log1p(visits),                       # visits_log
        min(fav_r, 1.0),                          # fav_r
        math.log1p(g["favorites"]),               # fav_log
        sess,                                     # sess
        math.log1p(g["days_since_release"]),      # age_log
        math.log1p(last1),                        # last1_log
        math.log1p(last3),                        # last3_log
        math.log1p(last7),                        # last7_log
        math.log1p(mean_all),                     # mean_log
        math.log1p(mx),                           # max_log
        slope,                                    # slope
        slope_r,                                  # slope_r
        resid,                                    # resid
        mx / max(last3, 1.0),                     # spike
        last1 / max(mx, 1.0),                     # last_over_max
        peak_pos,                                 # peak_pos
        float(active_days),                       # active_days
        float(lead_zeros),                        # lead_zeros
        math.log(need_day),                       # need_log
        math.log(max(last3, 0.5) / need_day),     # ratio_last3
        math.log(max(last1, 0.5) / need_day),     # ratio_last1
        math.log(max(visits + 30 * last3, 1.0) / 100000.0),   # proj_flat
        math.log(max(proj(0.30), 1.0) / 100000.0),            # proj_30
        math.log(max(proj(0.55), 1.0) / 100000.0),            # proj_55
        slope * sess / 20.0,                      # slope_x_sess
        slope * fav_r * 10.0,                     # slope_x_fav
        wk["drift_est"],                          # drift_est
        wk["drift_all"],                          # drift_all
        wk["elig_slope_mean"],                    # elig_slope_mean
        wk["elig_frac_pos"],                      # elig_frac_pos
        math.log(wk["n_elig"]),                   # n_elig_log
    ]


# ---------------------------------------------------------------- model
# Fitted weights live in model_data.py (exported from the training pipeline):
# MODEL_A is a gradient-boosted tree ensemble trained on simulated weeks,
# MODEL_B the same architecture trained on the public practice snapshots; the
# entry averages the two probabilities with weight BLEND_A on MODEL_A.
# KIND_CLF is a multinomial logistic regression over the four week features,
# class order [quiet, normal, viral, none].

from model_data import MODEL_A, MODEL_B, BLEND_A, KIND_CLF

KIND_RANGES = [(2, 4), (4, 8), (11, 18), (0, 0)]  # quiet, normal, viral, none


def _tree_eval(tree, x):
    f, th, lf, rt, v = tree["f"], tree["th"], tree["l"], tree["r"], tree["v"]
    node = 0
    while lf[node] >= 0:
        node = lf[node] if x[f[node]] <= th[node] else rt[node]
    return v[node]


def _gbm_proba(model, x):
    raw = model["init_logodds"]
    lr = model["lr"]
    for tree in model["trees"]:
        raw += lr * _tree_eval(tree, x)
    if raw >= 0:
        return 1.0 / (1.0 + math.exp(-raw))
    e = math.exp(raw)
    return e / (1.0 + e)


def _kind_posterior(wk):
    feats = [wk["drift_est"], wk["drift_all"], wk["elig_slope_mean"], wk["elig_frac_pos"]]
    z = [(feats[i] - KIND_CLF["mean"][i]) / KIND_CLF["scale"][i] for i in range(4)]
    logits = []
    for c in range(4):
        s = KIND_CLF["intercept"][c]
        for i in range(4):
            s += KIND_CLF["coef"][c][i] * z[i]
        logits.append(s)
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    tot = sum(exps)
    q = [0.0] * 4
    for idx, c in enumerate(KIND_CLF["classes"]):
        q[c] = exps[idx] / tot
    return q


# ---------------------------------------------------------------- policy

def _choose_picks(ids, probs, q):
    order = sorted(range(len(ids)), key=lambda i: -probs[i])
    sids = [ids[i] for i in order]
    p = [probs[i] for i in order]
    n_elig = len(probs)
    K = 20
    pmf = [0.0] * (K + 1)
    pmf[0] = 1.0
    for qq in probs:
        # the last bucket holds the tail (t >= K): its own mass stays, plus
        # the inflow from bucket K-1, so no probability mass is lost when a
        # viral week's expected breakout count runs past the table
        tail = pmf[K] + pmf[K - 1] * qq
        for t in range(K - 1, 0, -1):
            pmf[t] = pmf[t] * (1 - qq) + pmf[t - 1] * qq
        pmf[0] *= (1 - qq)
        pmf[K] = tail
    prior = [0.02] * (K + 1)
    for c in range(4):
        lo, hi = KIND_RANGES[c]
        if lo == hi:
            prior[lo] += q[c] * 25.0
        else:
            for t in range(lo, hi + 1):
                prior[t] += q[c] * 25.0 / (hi - lo + 1)
    post = [0.0] * (K + 1)
    tot = 0.0
    for t in range(K + 1):
        if t <= n_elig:
            post[t] = pmf[t] * prior[t]
            tot += post[t]
    if tot <= 0:
        return []
    post = [v / tot for v in post]
    best_k, best_e = 0, post[0]
    numer = 0.0
    for k in range(1, 11):
        if k > len(p):
            break
        numer += p[k - 1] * W_RANK[k - 1]
        e = 0.0
        for t in range(1, K + 1):
            e += post[t] * numer / D_CUM[max(k, min(t, 10))]
        if e > best_e:
            best_e, best_k = e, k
    return sids[:best_k]


def rank_snapshot(games):
    if not games:
        return []
    wk = _week_features(games)
    elig = [g for g in games if g["visits"] < 25000]
    if not elig:
        return []
    probs = []
    for g in elig:
        x = _game_features(g, wk)
        pa = _gbm_proba(MODEL_A, x)
        pb = _gbm_proba(MODEL_B, x)
        probs.append(BLEND_A * pa + (1.0 - BLEND_A) * pb)
    q = _kind_posterior(wk)
    return _choose_picks([g["id"] for g in elig], probs, q)


# ---------------------------------------------------------------- io

def main():
    if len(sys.argv) >= 3:
        in_path, out_path = sys.argv[1], sys.argv[2]
    else:
        in_dir = "/input"
        names = [n for n in os.listdir(in_dir) if n.endswith(".in")]
        if not names:
            return
        in_path = os.path.join(in_dir, names[0])
        out_path = os.path.join("/output", names[0][:-3] + ".out")
    with open(in_path, "r", encoding="utf-8") as fh:
        snap = json.load(fh)
    picks = rank_snapshot(snap["games"])
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(json.dumps({"ranked": picks}) + "\n")


if __name__ == "__main__":
    main()
