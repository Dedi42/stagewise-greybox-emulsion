"""E10b (additional analysis): common random numbers for paired EIG differences; EVSI debiased by sample splitting with importance-weight ESS.
Based on E10 (additional analysis) robust re-analysis of E6. Same setup as E6:
(original E6 docstring follows)
E6 (additional analysis): design of the NEXT batch as a pass-or-learn trade-off (Bayesian preposterior analysis).
For every candidate recipe of the recipe-guide grid (design.py, 192 recipes inside the plant ranges):
  P4(x)   probability of meeting the four items (D_z <= D_spec at discharge, PDI <= PDI_spec, X >= X_spec, viscosity <= eta_spec)
          = stage_twin/out/design_grid_prod.csv
  EIG(x)  expected information gain (nats) about the Dz, PDI and X constants from one production batch run at x
          (nested Monte Carlo over the frozen posterior samples; Gaussian likelihood on the model scale; blocks independent)
  dSD(x)  expected reduction of the posterior SD of P3(x*), the probability that the RECOMMENDED recipe x* meets the three
          reactor items (Dz, PDI, X), after observing a batch at x (importance re-weighting of the frozen posterior samples)
Frozen posteriors are only read (posteriors.pkl). Output: analyses/out/e6_next_batch_design.csv, e6_summary.json"""
import numpy as np, pandas as pd, json, itertools, sys, hashlib
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
from scipy.stats import norm
from scipy.special import logsumexp
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); B = fw.load_blocks(D=D)
R = recipe_frame(D, GRID); key = LEV; KK = grid_keys(R)           # 192-recipe grid in normalized levels (x ref, dT in K)
P4 = p4_lookup(KK)
S = min(len(B['Dz'].chain), len(B['PDI'].chain), len(B['X'].chain)); rng = np.random.default_rng(5)
blocks = {}
for k, ylim in limits().items():
    b = B[k]; b.chain = b.chain[:S]
    M = b.predict(R, sigma=False, rng=np.random.default_rng(3)) if k != 'X' else b.predict(R, sigma=False)
    blocks[k] = dict(M=np.asarray(M)[:S], s=b.chain[:S, -1], lim=ylim)


from scipy.stats import norm as _n
perm = rng.permutation(S); O, I = perm[:S // 2], perm[S // 2:]
I1, I2 = I[:len(I) // 2], I[len(I) // 2:]
def p3_all(idx):
    p = np.ones((len(idx), len(R)))
    for k, v in blocks.items():
        z = (v['lim'][1] - v['M'][idx]) / v['s'][idx, None]; p *= _n.cdf(z) if v['lim'][0] == 'le' else _n.cdf(-z)
    return p
P31, P32 = p3_all(I1), p3_all(I2); P3all = p3_all(I).mean(0)
best1 = int(P31.mean(0).argmax()); base2 = P32.mean(0)[best1]
Z = {k: np.random.default_rng(77 + j).normal(size=len(O)) for j, k in enumerate(blocks)}   # common random numbers
EI = np.zeros((len(R), len(O))); rows = []
for x in range(len(R)):
    LL1 = np.zeros((len(O), len(I1))); LL2 = np.zeros((len(O), len(I2))); LLi = np.zeros((len(O), len(I))); own = np.zeros(len(O))
    for k, v in blocks.items():
        y = v['M'][O, x] + v['s'][O] * Z[k]
        own += norm.logpdf(y, v['M'][O, x], v['s'][O]); LLi += norm.logpdf(y[:, None], v['M'][None, I, x], v['s'][None, I])
    EI[x] = own - (logsumexp(LLi, axis=1) - np.log(len(I)))
    LL1, LL2 = LLi[:, :len(I1)], LLi[:, len(I1):]
    W1 = np.exp(LL1 - LL1.max(1, keepdims=True)); W1 /= W1.sum(1, keepdims=True)
    W2 = np.exp(LL2 - LL2.max(1, keepdims=True)); W2 /= W2.sum(1, keepdims=True)
    ch = (W1 @ P31).argmax(1); val2 = (W2 @ P32)[np.arange(len(O)), ch]
    gain = val2 - base2; ess = 1 / (W2 ** 2).sum(1)
    rows.append(dict(**{c: KK[c].iloc[x] for c in key}, P4=P4[x], P3=P3all[x], EIG=EI[x].mean(), EIG_se=EI[x].std(ddof=1) / np.sqrt(len(O)),
                     EVSI_split=gain.mean(), EVSI_split_se=gain.std(ddof=1) / np.sqrt(len(O)), ESS_median=float(np.median(ess)), ESS_p05=float(np.percentile(ess, 5))))
o = pd.DataFrame(rows); o.to_csv(RES / 'e10b_crn_evsi.csv', index=False)
xs = int(np.nanargmax(P4)); f = pd.read_csv(RES / 'e10_eig_robust.csv'); fr = f.index[f.front_EIG_indep].tolist()
d = {}
for j in fr:
    if j == xs: continue
    df = EI[j] - EI[xs]; d[str(o.loc[j, key].tolist())] = dict(P4=float(o.P4[j]), dP4=float(o.P4[j] - o.P4[xs]), dEIG=float(df.mean()), dEIG_se=float(df.std(ddof=1) / np.sqrt(len(O))))
refi = GRID.index(PRESENT)
dp = EI[xs] - EI[refi]
summ = dict(spearman_P3_P4=float(o[['P3', 'P4']].corr('spearman').iloc[0, 1]), proposed_EIG=float(o.EIG[xs]), proposed_minus_present_EIG=float(dp.mean()),
            proposed_minus_present_se=float(dp.std(ddof=1) / np.sqrt(len(O))), EVSI_split_max=float(o.EVSI_split.max()),
            EVSI_split_max_se=float(o.EVSI_split_se[o.EVSI_split.idxmax()]), EVSI_split_proposed=float(o.EVSI_split[xs]), EVSI_split_present=float(o.EVSI_split[refi]),
            ESS_median_range=[float(o.ESS_median.min()), float(o.ESS_median.max())], ESS_p05_min=float(o.ESS_p05.min()), front_vs_proposed=d)
print(json.dumps(summ, indent=1, default=float)); json.dump(summ, open(RES / 'e10b_summary.json', 'w'), indent=1, default=float)
