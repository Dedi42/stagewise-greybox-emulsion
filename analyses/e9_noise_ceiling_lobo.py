"""E9 (additional analysis): noise ceiling pushed through the SAME leave-one-batch-out pipeline.
Truth = size submodel M1 at its frozen posterior median (correct form by construction) at the 14 actual recipes;
y_sim = truth + N(0, sigma_median). Each simulated data set is refitted leave-one-batch-out (MAP of the same prior and
likelihood) and the Spearman correlation of held-out predictions with y_sim over the 7 production batches is recorded.
Same MAP-LOBO pipeline applied to the real data, and to the same-scale mean (flat model).
Output: analyses/out/e9_noise_ceiling_lobo.json"""
import numpy as np, json, sys, hashlib
from scipy.optimize import minimize
from scipy.stats import spearmanr
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); B = fw.load_blocks(D=D); blk = B['Dz']
D = D[np.isfinite(D.Dz_end.values)].reset_index(drop=True)
prod = np.where(D.pilot.values == 0)[0]; th_med = np.median(blk.chain, 0)
def fit_map(Dtr, y):
    f = lambda t: -(blk.prior(t) + _ll(t, Dtr, y))
    r = minimize(f, th_med, method='Nelder-Mead', options=dict(maxiter=4000, xatol=1e-5, fatol=1e-7))
    return r.x
def _ll(t, Dd, y):
    s = t[-1]
    if s <= 0: return -np.inf
    rr = (y - blk.mu(t, Dd)) / s
    return float(np.sum(-0.5 * rr * rr - np.log(s)))
def lobo(y):
    p = np.empty(len(prod))
    for k, i in enumerate(prod):
        tr = np.arange(len(D)) != i
        th = fit_map(D[tr], y[tr]); p[k] = blk.mu(th, D.iloc[[i]])[0]
    return p
def flat(y):  # same-scale mean, leave one out
    return np.array([y[[j for j in prod if j != i]].mean() for i in prod])
y_real = np.log(D.Dz_end.values)
obs_model = spearmanr(lobo(y_real), y_real[prod])[0]; obs_flat = spearmanr(flat(y_real), y_real[prod])[0]
th_insample = fit_map(D, y_real); obs_insample = spearmanr(blk.mu(th_insample, D)[prod], y_real[prod])[0]
mu_true = blk.mu(th_med, D); sig = th_med[-1]; rng = np.random.default_rng(9); N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
r_m, r_f = [], []
for n in range(N):
    y = mu_true + rng.normal(0, sig, len(D))
    r_m.append(spearmanr(lobo(y), y[prod])[0]); r_f.append(spearmanr(flat(y), y[prod])[0])
    if n % 100 == 0: print(n, flush=True)
r_m, r_f = np.array(r_m), np.array(r_f)
p = float(np.mean(r_m <= obs_model)); se = float(np.sqrt(p * (1 - p) / N))
out = dict(N=N, sigma_truth=float(sig), observed_spearman_MAP_LOBO=float(obs_model), observed_spearman_insample=float(obs_insample),
           observed_spearman_flat_mean=float(obs_flat),
           correct_form_LOBO_spearman_median=float(np.median(r_m)), correct_form_p05=float(np.percentile(r_m, 5)), correct_form_p95=float(np.percentile(r_m, 95)),
           P_correct_form_le_observed=p, MC_SE=se, flat_mean_spearman_median=float(np.median(r_f)))
print(json.dumps(out, indent=1)); json.dump(out, open(RES / 'e9_noise_ceiling_lobo.json', 'w'), indent=1)
