"""E17 (additional analysis): the E15/E15b five-batch campaign with a data-driven Bayesian optimization (BO)
competitor. BO uses no mechanistic model and no literature priors: one Gaussian process per property (ln Dz, ln PDI, X;
Matern 5/2 + white noise, hyperparameters by marginal likelihood, inputs scaled to the grid ranges: one-shot SP, fed SP,
seed-shot time, agitation, ln of the seed-temperature decomposition ratio) and the constrained-BO acquisition
'probability of feasibility' (product over the three items of P(item met); Gardner et al., 2014; Gelbart et al., 2014).
  bo_cold: first batch = present recipe, then the GP is fitted on the campaign batches only;
  bo_warm: the GP also gets the seven production calibration batches (B6-B12 recipes), with outcomes simulated from the
           same true plant, i.e. the plant history a BO user would start from.
Same true plants (600 posterior draws), outcome noise streams, scenarios (none | both) and baseline policies as E15b.
Frozen posteriors only read. Output: analyses/out/e17_campaign_bo_<scenario>.csv, e17_summary_<scenario>.json"""
import numpy as np, pandas as pd, json, itertools, sys, hashlib, warnings
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel as Ck
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings('ignore', category=ConvergenceWarning); warnings.filterwarnings('ignore', category=UserWarning)
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); B = fw.load_blocks(D=D)
grid = GRID; R = recipe_frame(D, grid)              # 192-recipe grid in normalized levels (x ref, dT in K)
HB = ['B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12']; Hd = D[D.batch.isin(HB)].copy()
lim = limits()
S = min(len(B[k].chain) for k in lim)
def pred(T, k): return np.asarray(B[k].predict(T, sigma=False, rng=np.random.default_rng(3)) if k != 'X' else B[k].predict(T, sigma=False))[:S]
M = {k: pred(R, k) for k in lim}; MH = {k: pred(Hd, k) for k in lim}
SG = {k: B[k].chain[:S, -1] for k in lim}
SC = sys.argv[1]
rs = np.asarray(R['rho_s'], float)
gi = {g: i for i, g in enumerate(grid)}; PRES = gi[PRESENT]
lr = np.log(rs / rs[PRES]); lrh = np.log(np.asarray(Hd['rho_s'], float) / rs[PRES])
p3s = np.ones((S, len(grid)))
for k, (d, l) in lim.items():
    z = (l - M[k]) / SG[k][:, None]; p3s *= norm.cdf(z) if d == 'le' else norm.cdf(-z)
def feat(sp0, spaq, ts, rpm, kd):
    # inputs scaled to the grid ranges, in normalized levels (x ref; ln k_d ratio of the seed temperature)
    lo = np.array([2 / 3, 0.4, 4 / 7, 5 / 7, np.log(st.kd_ratio(-4.0))]); hi = np.array([4 / 3, 1.3, 8 / 7, 1.0, np.log(st.kd_ratio(0.0))])
    x = np.column_stack([sp0 / pc.ref('SP0_phm'), spaq / pc.ref('SPaq_phm'), ts / pc.ref('t_shot_min'), rpm / pc.ref('rpm_seed'), np.log(kd)])
    return (x - lo) / (hi - lo)
XG = feat(R.SP0, R.SPaq, R.t_shot, R.rpm_seed, R.kd_seed)
XH = feat(Hd.SP0, Hd.SPaq, Hd.t_shot.fillna(pc.ref('t_shot_min')), Hd.rpm_seed, Hd.kd_seed)
def truth(j, rng):
    MT = {k: M[k][j].copy() for k in lim}; MTH = {k: MH[k][j].copy() for k in lim}
    if SC in ('slope', 'both'):
        d = rng.normal(0, 0.5); MT['PDI'] += d * lr; MTH['PDI'] += d * lrh
    if SC in ('lof', 'both'):
        for k in lim: MT[k] += rng.normal(0, 0.5 * SG[k][j], len(grid)); MTH[k] += rng.normal(0, 0.5 * SG[k][j], len(HB))
    p = np.ones(len(grid))
    for k, (d, l) in lim.items():
        z = (l - MT[k]) / SG[k][j]; p *= norm.cdf(z) if d == 'le' else norm.cdf(-z)
    return MT, MTH, p
# OVAT (one-variable-at-a-time moves of plant practice): common_analyses.OVAT, normalized levels
def gp_pof(X, Y):
    pof = np.ones(len(grid))
    for k, (d, l) in lim.items():
        y = np.array(Y[k]); n = len(y)
        kern = Ck(1.0, (1e-2, 1e2)) * Matern(length_scale=np.ones(5), length_scale_bounds=(0.05, 20), nu=2.5) + WhiteKernel(0.1, (1e-4, 1.0))
        g = GaussianProcessRegressor(kern, normalize_y=True, optimizer='fmin_l_bfgs_b' if n >= 3 else None, random_state=0).fit(X, y)
        m, s = g.predict(XG, return_std=True); s = np.maximum(s, 1e-9)
        pof *= norm.cdf((l - m) / s) if d == 'le' else norm.cdf((m - l) / s)
    return pof
def run(policy, j, rng, MT, MTH, pt, order, hy, T=5):
    w = np.full(S, 1 / S); cur = list(grid[PRES]); passes = 0.0; xs = []
    Xo = list(XH) if policy == 'bo_warm' else []; Yo = {k: list(hy[k]) if policy == 'bo_warm' else [] for k in lim}
    for t in range(T):
        if policy == 'present': x = PRES
        elif policy == 'greedy': x = int((w @ p3s).argmax())
        elif policy == 'ovat': trial = list(cur); i_, v_ = OVAT[order[t]]; trial[i_] = v_; x = gi[tuple(trial)]
        elif policy == 'bo_cold': x = PRES if t == 0 else int(gp_pof(np.array(Xo), Yo).argmax())
        elif policy == 'bo_warm': x = int(gp_pof(np.array(Xo), Yo).argmax())
        y = {k: MT[k][x] + SG[k][j] * rng.normal() for k in lim}
        met = all((y[k] <= l) if d == 'le' else (y[k] >= l) for k, (d, l) in lim.items())
        if policy == 'ovat' and met: cur = list(grid[x])
        passes += pt[x]; xs.append(x)
        if policy.startswith('bo'):
            Xo.append(XG[x]); [Yo[k].append(y[k]) for k in lim]
        lw = sum(norm.logpdf(y[k], M[k][:, x], SG[k]) for k in lim); w = w * np.exp(lw - lw.max()); w /= w.sum()
    if policy == 'present': final = PRES
    elif policy == 'ovat': final = gi[tuple(cur)]
    elif policy.startswith('bo'): final = int(gp_pof(np.array(Xo), Yo).argmax())
    else: final = int((w @ p3s).argmax())
    return dict(policy=policy, truth=j, passes=passes, final_P3=pt[final], regret=pt.max() - pt[final], first=xs[0])
NP = int(sys.argv[2]) if len(sys.argv) > 2 else 600
rng = np.random.default_rng(15); truths = rng.choice(S, 600, replace=False)[:NP]; rows = []
for n, j in enumerate(truths):
    r0 = np.random.default_rng(50_000 + n); MT, MTH, pt = truth(j, r0); order = r0.permutation(5)
    hy = {k: MTH[k] + SG[k][j] * np.random.default_rng(90_000 + n).normal(size=len(HB)) for k in lim}
    for pol in ['present', 'ovat', 'greedy', 'bo_cold', 'bo_warm']:
        rows.append(run(pol, j, np.random.default_rng(10_000 + n), MT, MTH, pt, order, hy))
    if n % 100 == 0: print(n, flush=True)
O = pd.DataFrame(rows); O.to_csv(RES / f'e17_campaign_bo_{SC}.csv', index=False)
summ = {}; base = O[O.policy == 'greedy'].set_index('truth')
for pol, g in O.groupby('policy'):
    g = g.set_index('truth'); dp = g.passes - base.passes
    summ[pol] = dict(passes_mean=g.passes.mean(), passes_se=g.passes.std(ddof=1) / np.sqrt(len(g)), final_P3=g.final_P3.mean(),
                     regret_mean=g.regret.mean(), d_passes_vs_greedy=dp.mean(), d_passes_se=dp.std(ddof=1) / np.sqrt(len(g)))
summ['n_plants'] = len(truths)
print(json.dumps(summ, indent=1, default=float)); json.dump(summ, open(RES / f'e17_summary_{SC}.json', 'w'), indent=1, default=float)
