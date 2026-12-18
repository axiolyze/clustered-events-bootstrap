import numpy as np, itertools

YEAR = 360
MONTH = 30
SITES = 4
GAMMA_SHAPE = 2.0
LEVELS = (0.90, 0.94, 0.99)
REGIMES = {
    "short": dict(p01=0.10, p11=0.70, site_p=0.35, hours_mean=3.0),
    "long":  dict(p01=0.07 / 3, p11=0.93, site_p=0.35, hours_mean=3.0),
    "high":  dict(p01=0.35, p11=0.88, site_p=0.55, hours_mean=5.0),
}

def stationary_active(r):
    return r["p01"] / (r["p01"] + 1 - r["p11"])

def simulate_days(rng, r, n_paths, n_days, start_active=None):
    state = rng.random(n_paths) < stationary_active(r) if start_active is None else start_active.copy()
    out = np.zeros((n_paths, n_days))
    for t in range(n_days):
        u = rng.random(n_paths)
        state = np.where(state, u < r["p11"], u < r["p01"])
        closed = 1 + rng.binomial(SITES - 1, r["site_p"], n_paths)
        hours = rng.gamma(GAMMA_SHAPE, r["hours_mean"] / GAMMA_SHAPE, (n_paths, SITES))
        mask = np.arange(SITES)[None, :] < closed[:, None]
        out[:, t] = np.where(state, np.minimum(hours * mask, 24.0).sum(1), 0.0)
    return out, state

def history(rng, segments):
    parts, state = [], None
    for name, n in segments:
        x, state = simulate_days(rng, REGIMES[name], 1, n, state)
        parts.append(x[0])
    return np.concatenate(parts)

def method_independent_days(rng, q, n_sims, horizon):
    pos = q[q > 0]
    active = rng.random((n_sims, horizon)) < (q > 0).mean()
    return (active * rng.choice(pos, (n_sims, horizon))).sum(1)

def months_of(q):
    return q[: len(q) // MONTH * MONTH].reshape(-1, MONTH).sum(1)

def method_months(rng, q, n_sims, horizon):
    m = months_of(q)
    return m[rng.integers(len(m), size=(n_sims, horizon // MONTH))].sum(1)

def fragments(q, max_gap):
    first = np.flatnonzero(q > 0)[0]
    q = np.concatenate([q[first:], q[:first]])
    idx = np.flatnonzero(q > 0)
    starts = [0] + [b for a, b in zip(idx[:-1], idx[1:]) if b - a > max_gap + 1]
    bounds = starts + [len(q)]
    return [q[bounds[k]:bounds[k + 1]] for k in range(len(starts))]

def longest_run(x):
    best = cur = 0
    for v in x > 0:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best

def fragment_stats(fr):
    spans = [np.flatnonzero(f > 0)[-1] + 1 for f in fr]
    return dict(n=len(fr), longest_fragment=max(len(f) for f in fr), longest_span=max(spans),
                longest_run=max(longest_run(f) for f in fr))

def method_fragments(rng, q, n_sims, horizon, max_gap=3):
    fr = fragments(q, max_gap)
    lens = np.array([len(f) for f in fr]); cums = [np.concatenate([[0], np.cumsum(f)]) for f in fr]
    out = np.empty(n_sims)
    for s in range(n_sims):
        tot, acc = 0.0, 0
        while acc < horizon:
            k = rng.integers(len(fr)); take = min(lens[k], horizon - acc)
            tot += cums[k][take]; acc += take
        out[s] = tot
    return out, fr

def months_exact_prob(q, horizon, threshold):
    m = months_of(q)
    return np.mean([sum(c) > threshold for c in itertools.product(m, repeat=horizon // MONTH)])

def describe(v):
    v = 100 * np.array(v)
    return f"mean {v.mean():5.1f}%  median {np.median(v):5.1f}%  q10 {np.quantile(v,.1):5.1f}%  q90 {np.quantile(v,.9):5.1f}%  max {v.max():5.2f}%"

def run(seed=20261218, n_hist=100, n_sims=4000, n_truth=200000):
    rng = np.random.default_rng(seed)
    print("regimes: day chain p01, p11; extra sites binomial(3, site_p); hours per disrupted site gamma(shape %.0f, mean hours_mean), capped at 24" % GAMMA_SHAPE)
    truth = {}
    for name, r in REGIMES.items():
        t, _ = simulate_days(rng, r, n_truth, YEAR)
        t = t.sum(1)
        truth[name] = dict(t=t, thr={a: np.quantile(t, a) for a in LEVELS})
        print(f"  {name:5s} p01 {r['p01']:.4f} p11 {r['p11']:.2f} active share {stationary_active(r):.3f} mean run {1/(1-r['p11']):.1f} d "
              f"site_p {r['site_p']} hours_mean {r['hours_mean']} | annual mean {t.mean():.0f}; "
              + "; ".join(f"q{int(a*100)} {truth[name]['thr'][a]:.0f}" for a in LEVELS)
              + f"; q94/mean {truth[name]['thr'][0.94]/t.mean():.2f}")
    print(f"Monte Carlo SE of one bootstrap estimate at p=6% with {n_sims} years: {100*np.sqrt(0.06*0.94/n_sims):.2f} pp")
    scenarios = {
        "stationary_short": ([("short", 540)], "short"),
        "stationary_long": ([("long", 540)], "long"),
        "regime_shift": ([("short", 360), ("high", 180)], "high"),
        "recent_only": ([("high", 180)], "high"),
    }
    for name, (segs, future) in scenarios.items():
        tt = truth[future]
        est = {(m, a): [] for m in ["independent", "months", "fragments"] for a in LEVELS}
        gaps = {g: [] for g in (0, 1, 7)}
        stats, window_level = [], []
        oos = {a: [] for a in LEVELS}
        for h in range(n_hist):
            q = history(rng, segs)
            sims = {"independent": method_independent_days(rng, q, n_sims, YEAR),
                    "months": method_months(rng, q, n_sims, YEAR)}
            sims["fragments"], fr = method_fragments(rng, q, n_sims, YEAR)
            for m, x in sims.items():
                for a in LEVELS:
                    est[(m, a)].append((x > tt["thr"][a]).mean())
            stats.append(fragment_stats(fr))
            for a in LEVELS:
                oos[a].append((tt["t"] > np.quantile(sims["fragments"], a)).mean())
            window_level.append(q[-180:].sum() * 2 / tt["t"].mean())
            if name.startswith("stationary"):
                for g in gaps:
                    x, _ = method_fragments(rng, q, n_sims, YEAR, g)
                    gaps[g].append((x > tt["thr"][0.94]).mean())
        print(f"\n== {name} ({n_hist} independent histories of {sum(n for _, n in segs)} days, future regime: {future})")
        med = lambda k: np.median([s[k] for s in stats])
        print(f"  fragments per history median {med('n'):.0f}; longest fragment {med('longest_fragment'):.0f} d, "
              f"of which active span {med('longest_span'):.0f} d, longest unbroken active run {med('longest_run'):.0f} d")
        for a in LEVELS:
            print(f"  trigger at true q{int(a*100)} (true P = {100*(1-a):.0f}%)")
            for m in ["independent", "months", "fragments"]:
                print(f"    {m:12s} {describe(est[(m, a)])}")
        if name.startswith("stationary"):
            for g, v in gaps.items():
                print(f"    fragments, gap tolerance {g} d (q94): {describe(v)}")
            print(f"    fragments, gap tolerance 3 d (q94): {describe(est[('fragments', 0.94)])}")
        for a in LEVELS:
            v = 100 * np.array(oos[a])
            print(f"  out-of-sample exceedance of the q{int(a*100)} trigger estimated by fragments (same {len(tt['t'])} future years for all histories): median {np.median(v):.1f}%, q25 {np.quantile(v,.25):.1f}%, q75 {np.quantile(v,.75):.1f}%")
        hits = {m: sum(e > 0 for e in est[(m, 0.94)]) for m in ["independent", "months", "fragments"]}
        print(f"  histories with at least one resampled year above the true q94 trigger: {hits}")
        w = np.array(window_level)
        print(f"  last-180-day level x2 relative to true annual mean: q10 {np.quantile(w,.1):.2f}, median {np.median(w):.2f}, q90 {np.quantile(w,.9):.2f}")
    q = history(rng, [("short", 180)])
    thr = truth["short"]["thr"][0.94] / 2
    ex = months_exact_prob(q, 180, thr)
    sim = np.mean([(method_months(rng, q, 250000, 180) > thr).mean() for k in range(4)])
    print(f"\nimplementation check, month bootstrap: 6 observed months, 6-month horizon, all 6^6 = 46656 combinations: exact {100*ex:.2f}% vs 1000000 simulated {100*sim:.2f}% (MC SE {100*np.sqrt(ex*(1-ex)/1e6):.2f} pp)")

if __name__ == "__main__":
    run()
