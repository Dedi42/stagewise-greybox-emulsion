"""E10 (additional analysis) robust re-analysis of E6. Same setup as E6:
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

# ---- E10: EIG with independent inner samples (upper-biased NMC) and the E6 reuse estimator (lower bound), MC SE,
# EIG without the size block M1, and a decision-focused value: expected value of sample information (EVSI) for the P3 choice.
from scipy.stats import norm as _n
perm = rng.permutation(S); O, I = perm[:S // 2], perm[S // 2:]
def p3_all(idx):
    p = np.ones((len(idx), len(R)))
    for k, v in blocks.items():
        z = (v['lim'][1] - v['M'][idx]) / v['s'][idx, None]; p *= _n.cdf(z) if v['lim'][0] == 'le' else _n.cdf(-z)
    return p
P3I = p3_all(I); best_now = P3I.mean(0).max(); xs3 = int(P3I.mean(0).argmax())
rows = []
for x in range(len(R)):
    res = {}
    for tag, ks in (('all', ['Dz', 'PDI', 'X']), ('noDz', ['PDI', 'X'])):
        LLo = np.zeros((len(O), len(I))); own = np.zeros(len(O)); LLr = np.zeros((len(O), len(O)))
        for k in ks:
            v = blocks[k]; y = v['M'][O, x] + v['s'][O] * rng.normal(size=len(O))
            LLo += norm.logpdf(y[:, None], v['M'][None, I, x], v['s'][None, I]); own += norm.logpdf(y, v['M'][O, x], v['s'][O])
            LLr += norm.logpdf(y[:, None], v['M'][None, O, x], v['s'][None, O])
        e_ind = own - (logsumexp(LLo, axis=1) - np.log(len(I))); e_reu = np.diag(LLr) - (logsumexp(LLr, axis=1) - np.log(len(O)))
        res[tag] = (e_ind.mean(), e_ind.std(ddof=1) / np.sqrt(len(O)), e_reu.mean())
        if tag == 'all':
            W = np.exp(LLo - LLo.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
            post = W @ P3I; evsi = post.max(1).mean() - best_now; switch = float(np.mean(post.argmax(1) != xs3))
    rows.append(dict(**{c: KK[c].iloc[x] for c in key}, P4=P4[x], EIG_indep=res['all'][0], EIG_indep_se=res['all'][1], EIG_reuse_lower=res['all'][2],
                     EIG_noDz=res['noDz'][0], EIG_noDz_se=res['noDz'][1], EVSI_P3=evsi, P_switch_choice=switch))
o = pd.DataFrame(rows)
def front(col):
    oo = o.sort_values('P4', ascending=False).reset_index(); f = []; b = -1
    for _, r in oo.iterrows():
        if r[col] > b + 1e-9: f.append(int(r['index'])); b = r[col]
    return f
for col in ('EIG_indep', 'EIG_noDz', 'EVSI_P3'): o['front_' + col] = o.index.isin(front(col))
o.to_csv(RES / 'e10_eig_robust.csv', index=False)
xstar = int(np.nanargmax(P4)); refi = GRID.index(PRESENT)
summ = dict(S_outer=len(O), S_inner=len(I), x_star=o.loc[xstar, key].to_dict(), x_star_P3_argmax_same=bool(xs3 == xstar))
for nm, i in (('proposed', xstar), ('present', refi)):
    for c in ('P4', 'EIG_indep', 'EIG_indep_se', 'EIG_reuse_lower', 'EIG_noDz', 'EIG_noDz_se', 'EVSI_P3', 'P_switch_choice'): summ[f'{nm}_{c}'] = float(o.loc[i, c])
    for c in ('front_EIG_indep', 'front_EIG_noDz', 'front_EVSI_P3'): summ[f'{nm}_{c}'] = bool(o.loc[i, c])
im = o.EIG_indep.idxmax(); summ.update(EIG_indep_max=float(o.EIG_indep.max()), P4_at_EIG_indep_max=float(o.loc[im, 'P4']), EVSI_max=float(o.EVSI_P3.max()),
            P4_at_EVSI_max=float(o.loc[o.EVSI_P3.idxmax(), 'P4']), x_EVSI_max=o.loc[o.EVSI_P3.idxmax(), key].to_dict(),
            share_grid_dominating_present=float(np.mean((o.P4 > o.loc[refi, 'P4']) & (o.EIG_indep > o.loc[refi, 'EIG_indep']))),
            spearman_EIG_indep_vs_reuse=float(o[['EIG_indep', 'EIG_reuse_lower']].corr('spearman').iloc[0, 1]))
print(json.dumps(summ, indent=1, default=float)); json.dump(summ, open(RES / 'e10_summary.json', 'w'), indent=1, default=float)
