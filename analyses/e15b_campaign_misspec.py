"""E15b: E15 with a misspecified true plant (additional analysis). Scenario slope: true PDI mean shifted by d*ln(rho_s/rho_s,present), d ~ N(0, 0.5) per plant (the scale-specific slope the data cannot test). Scenario lof: per-recipe lack-of-fit offsets, SD 0.5 sigma_k, on Dz, PDI and X. Scenario both. One-variable-at-a-time moves in random order per plant. ESS of the re-weighted draws after batch 5 reported.
Based on: E15 (additional analysis): what the plant gains over the next five batches.
Preposterior simulation of a five-batch campaign on the 192-recipe grid. For each of 600 'true' plants (theta_j drawn
from the frozen posterior, Dz, PDI and X submodels) every policy runs five batches; each outcome is simulated from
the true plant, the posterior is updated by importance re-weighting of the 1400 draws, and the next recipe is chosen.
Policies: present recipe always; one-variable-at-a-time plant practice (move one variable per batch from the present
recipe, keep the move only if that batch met the three reactor items); greedy (highest current P3); pass-or-learn
(highest information among recipes within 0.05 of the best P3); learn-only (highest information).
Information = Gaussian approximation sum_k 0.5 ln(1 + Var_w[mu_k(x)] / E_w[sigma_k^2]).
Reported: expected number of batches meeting the three reactor items (true pass probability summed over batches),
true P3 of the recipe recommended after five batches, regret against the true best recipe, share with regret < 0.02.
Frozen posteriors only read. Output: analyses/out/e15_campaign.csv, e15_summary.json"""
import numpy as np, pandas as pd, json, itertools, sys, hashlib
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
from scipy.stats import norm
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); B = fw.load_blocks(D=D)
grid = GRID; R = recipe_frame(D, grid)              # 192-recipe grid in normalized levels (x ref, dT in K)
lim = limits()
S = min(len(B[k].chain) for k in lim)
M = {k: np.asarray(B[k].predict(R, sigma=False, rng=np.random.default_rng(3)) if k != 'X' else B[k].predict(R, sigma=False))[:S] for k in lim}
SG = {k: B[k].chain[:S, -1] for k in lim}
SC = sys.argv[1]
rs = np.asarray(R['rho_s'], float); lr = np.log(rs / rs[0])
p3s = np.ones((S, len(grid)))
for k, (d, l) in lim.items():
    z = (l - M[k]) / SG[k][:, None]; p3s *= norm.cdf(z) if d == 'le' else norm.cdf(-z)
gi = {g: i for i, g in enumerate(grid)}; PRES = gi[PRESENT]; lr = lr - lr[PRES]
def truth(j, rng):
    MT = {k: M[k][j].copy() for k in lim}
    if SC in ('slope', 'both'): MT['PDI'] += rng.normal(0, 0.5) * lr
    if SC in ('lof', 'both'):
        for k in lim: MT[k] += rng.normal(0, 0.5 * SG[k][j], len(grid))
    p = np.ones(len(grid))
    for k, (d, l) in lim.items():
        z = (l - MT[k]) / SG[k][j]; p *= norm.cdf(z) if d == 'le' else norm.cdf(-z)
    return MT, p
# OVAT (one-variable-at-a-time moves of plant practice): common_analyses.OVAT, normalized levels
def info(w):
    tot = 0
    for k in lim:
        m = w @ M[k]; v = w @ (M[k] ** 2) - m ** 2; tot += 0.5 * np.log1p(np.maximum(v, 0) / (w @ SG[k] ** 2))
    return tot
def run(policy, j, rng, MT, pt, order, T=5):
    w = np.full(S, 1 / S); cur = list(grid[PRES]); passes = 0.0; xs = []
    for t in range(T):
        P = w @ p3s
        if policy == 'present': x = PRES
        elif policy == 'greedy': x = int(P.argmax())
        elif policy == 'learn': x = int(info(w).argmax())
        elif policy == 'pass_or_learn':
            ok = np.where(P >= P.max() - 0.05)[0]; x = int(ok[info(w)[ok].argmax()])
        elif policy == 'ovat':
            trial = list(cur); i_, v_ = OVAT[order[t]]; trial[i_] = v_; x = gi[tuple(trial)]
        y = {k: MT[k][x] + SG[k][j] * rng.normal() for k in lim}
        met = all((y[k] <= l) if d == 'le' else (y[k] >= l) for k, (d, l) in lim.items())
        if policy == 'ovat' and met: cur = list(grid[x])
        passes += pt[x]; xs.append(x)
        lw = sum(norm.logpdf(y[k], M[k][:, x], SG[k]) for k in lim); w = w * np.exp(lw - lw.max()); w /= w.sum()
    final = gi[tuple(cur)] if policy == 'ovat' else int((w @ p3s).argmax())
    if policy == 'present': final = PRES
    return dict(policy=policy, truth=j, passes=passes, final_P3=pt[final], regret=pt.max() - pt[final], first=xs[0], ess=1 / (w ** 2).sum())
rng = np.random.default_rng(15); truths = rng.choice(S, 600, replace=False); rows = []
for n, j in enumerate(truths):
    r0 = np.random.default_rng(50_000 + n); MT, pt = truth(j, r0); order = r0.permutation(5)
    for pol in ['present', 'ovat', 'greedy', 'pass_or_learn', 'learn']:
        rows.append(run(pol, j, np.random.default_rng(10_000 + n), MT, pt, order))     # same outcome noise stream for every policy
O = pd.DataFrame(rows); O.to_csv(RES / f'e15b_campaign_{SC}.csv', index=False)
summ = {}
base = O[O.policy == 'greedy'].set_index('truth')
for pol, g in O.groupby('policy'):
    g = g.set_index('truth'); dp = g.passes - base.passes; dr = g.regret - base.regret
    summ[pol] = dict(passes_mean=g.passes.mean(), passes_se=g.passes.std(ddof=1) / np.sqrt(len(g)), final_P3=g.final_P3.mean(),
                     regret_mean=g.regret.mean(), share_regret_lt_0p02=float((g.regret < 0.02).mean()),
                     d_passes_vs_greedy=dp.mean(), d_passes_se=dp.std(ddof=1) / np.sqrt(len(g)), d_regret_vs_greedy=dr.mean(), d_regret_se=dr.std(ddof=1) / np.sqrt(len(g)))
summ['ess_after5_median'] = O.groupby('policy').ess.median().to_dict(); summ['greedy_first_is_proposed'] = float((O[O.policy == 'greedy']['first'] == gi[PROPOSED]).mean())
print(json.dumps(summ, indent=1, default=float)); json.dump(summ, open(RES / f'e15b_summary_{SC}.json', 'w'), indent=1, default=float)
