"""E9b (round 2): same pipeline, null scatter = replicate SD 0.044 (pure error), and truth/scatter drawn from the posterior.
E9 (additional analysis): noise ceiling pushed through the SAME leave-one-batch-out pipeline.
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
from scipy.stats import spearmanr as _sp
Lm = __import__('pandas').read_csv(OUT / 'lobo_Dz_reactor.csv').set_index('batch')
mcmc_obs = float(_sp(Lm.med[D.batch.values[prod]], Lm.y[D.batch.values[prod]])[0])
N = int(sys.argv[1]) if len(sys.argv) > 1 else 1000; rng = np.random.default_rng(19); out = dict(N=N, observed_MAP=float(obs_model), observed_MCMC_LOBO=mcmc_obs)
for tag in ('sigma_rep_0.044', 'posterior_draws'):
    r = []
    for n in range(N):
        if tag == 'posterior_draws':
            th = blk.chain[rng.integers(len(blk.chain))]; y = blk.mu(th, D) + rng.normal(0, th[-1], len(D))
        else:
            y = blk.mu(th_med, D) + rng.normal(0, 0.044, len(D))
        r.append(spearmanr(lobo(y), y[prod])[0])
        if n % 100 == 0: print(tag, n, flush=True)
    r = np.array(r); p = float(np.mean(r <= obs_model))
    out[tag] = dict(median=float(np.median(r)), p05=float(np.percentile(r, 5)), p95=float(np.percentile(r, 95)), P_le_observed=p, MC_SE=float(np.sqrt(p * (1 - p) / N)))
print(json.dumps(out, indent=1)); json.dump(out, open(RES / 'e9b_noise_ceiling.json', 'w'), indent=1)
