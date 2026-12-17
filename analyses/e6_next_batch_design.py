"""E6 (additional analysis): design of the NEXT batch as a pass-or-learn trade-off (Bayesian preposterior analysis).
For every candidate recipe of the recipe-guide grid (design.py, 192 recipes inside the plant ranges, normalized levels):
  P4(x)   probability of meeting the four items (D_z <= D_spec at discharge, PDI <= PDI_spec, X >= X_spec, viscosity <= eta_spec)
          = stage_twin/out/design_grid_prod.csv
  EIG(x)  expected information gain (nats) about the D_z, PDI and X constants from one production batch run at x
          (nested Monte Carlo over the frozen posterior samples; Gaussian likelihood on the model scale; blocks independent)
  dSD(x)  expected reduction of the posterior SD of P3(x*), the probability that the RECOMMENDED recipe x* meets the three
          reactor items (D_z, PDI, X), after observing a batch at x (importance re-weighting of the frozen posterior samples)
Frozen posteriors are only read (posteriors.pkl, withheld; hash checked). Output: analyses/out/e6_next_batch_design.csv,
e6_summary.json (recipes in normalized levels: x ref, dT in K)."""
import numpy as np, pandas as pd, json
from scipy.stats import norm
from scipy.special import logsumexp
from common_analyses import RES, st, fw, check_frozen, GRID, LEV, PRESENT, recipe_frame, grid_keys, p4_lookup, limits
check_frozen()
D, _ = st.load(); B = fw.load_blocks(D=D)
R = recipe_frame(D, GRID)
key = LEV
K = grid_keys(R)
P4 = p4_lookup(K)
S = min(len(B['Dz'].chain), len(B['PDI'].chain), len(B['X'].chain)); rng = np.random.default_rng(5)
blocks = {}
for k, ylim in limits().items():
    b = B[k]; b.chain = b.chain[:S]
    M = b.predict(R, sigma=False, rng=np.random.default_rng(3)) if k != 'X' else b.predict(R, sigma=False)
    blocks[k] = dict(M=np.asarray(M)[:S], s=b.chain[:S, -1], lim=ylim)
xs = int(np.nanargmax(P4))                                   # recommended recipe x* (highest P4 on the grid)
p3 = np.ones(S)
for k, v in blocks.items():
    z = (v['lim'][1] - v['M'][:, xs]) / v['s']; p3 *= norm.cdf(z) if v['lim'][0] == 'le' else norm.cdf(-z)
sd0 = p3.std()
EIG = np.zeros(len(R)); dSD = np.zeros(len(R))
for x in range(len(R)):
    LL = np.zeros((S, S))                                    # LL[j, s] = log p(y_j | theta_s), y_j simulated from theta_j
    for k, v in blocks.items():
        y = v['M'][:, x] + v['s'] * rng.normal(size=S)
        LL += norm.logpdf(y[:, None], v['M'][None, :, x], v['s'][None, :])
    EIG[x] = np.mean(np.diag(LL) - (logsumexp(LL, axis=1) - np.log(S)))
    W = np.exp(LL - LL.max(1, keepdims=True)); W /= W.sum(1, keepdims=True)
    m = W @ p3; sdpost = np.sqrt(np.maximum(W @ p3 ** 2 - m ** 2, 0)); dSD[x] = sd0 - sdpost.mean()
out = K.copy(); out['P4'] = P4; out['EIG_nats'] = EIG; out['dSD_P3_xstar'] = dSD
# evidence upgrade: does x move a variable outside the production values run so far (B6-B12)? (checked in plant units;
# 0.01: plant values are logged to about 0.1 %)
prod = D[D.pilot == 0]
out['new_at_production'] = [', '.join(nm for nm, c, lo, hi in [('SP0', 'SP0', prod.SP0.min(), prod.SP0.max()), ('SPaq', 'SPaq', prod.SPaq.min(), prod.SPaq.max()),
                            ('t_shot', 't_shot', prod.t_shot.min(), prod.t_shot.max())] if not (lo - 0.01 <= r[c] <= hi + 0.01)) for _, r in R.iterrows()]
# Pareto front (maximize P4 and EIG)
o = out.sort_values('P4', ascending=False).reset_index(drop=True); front = []; best = -1
for i, r in o.iterrows():
    if r.EIG_nats > best + 1e-9: front.append(i); best = r.EIG_nats
o['pareto'] = False; o.loc[front, 'pareto'] = True
o.to_csv(RES / 'e6_next_batch_design.csv', index=False)
isref = np.all([np.isclose(o[c], v) for c, v in zip(key, PRESENT)], axis=0)
ref_row = o[isref].iloc[0]
summ = dict(n_candidates=len(o), S_posterior_samples=int(S), x_star=o.iloc[0][key].to_dict(), P4_x_star=o.iloc[0].P4,
            EIG_x_star=o.iloc[0].EIG_nats, EIG_max=o.EIG_nats.max(), x_EIGmax=o.loc[o.EIG_nats.idxmax(), key].to_dict(),
            P4_at_EIGmax=o.loc[o.EIG_nats.idxmax(), 'P4'], EIG_reference_recipe=ref_row.EIG_nats, P4_reference_recipe=ref_row.P4,
            P3_x_star_prior_mean=float(p3.mean()), P3_x_star_sd_now=float(sd0), dSD_if_run_x_star=float(o.iloc[0].dSD_P3_xstar),
            dSD_max=float(o.dSD_P3_xstar.max()), x_dSDmax=o.loc[o.dSD_P3_xstar.idxmax(), key].to_dict(),
            P4_at_dSDmax=float(o.loc[o.dSD_P3_xstar.idxmax(), 'P4']), dSD_reference_recipe=float(ref_row.dSD_P3_xstar),
            pareto=o[o.pareto][key + ['P4', 'EIG_nats', 'dSD_P3_xstar', 'new_at_production']].round(3).to_dict('records'))
json.dump(summ, open(RES / 'e6_summary.json', 'w'), indent=1, default=float)
print(json.dumps(summ, indent=1, default=float))
