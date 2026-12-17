"""E13 (additional analysis): (a) P3/P4 without the independence assumption: residual correlation of
Dz, PDI and X estimated from the held-out (LOBO) residuals of the 14 batches, imposed as a Gaussian copula on the
submodel residuals; (b) seed-temperature excursion of the proposed recipe (0-9 K above the reference, the worst-case heat
rise of the shorter shot): P3, and whether the seed radical flux rho_s lies above the range of the production and of all calibration
batches (flags only; rho_s is computed internally and no rho_s value is written). Frozen posteriors only read.
Output: analyses/out/e13_corr_heat.json"""
import numpy as np, pandas as pd, json, sys, hashlib
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
from scipy.stats import norm
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); B = fw.load_blocks(D=D)
res = {}
for k, f in [('Dz', 'lobo_Dz_reactor'), ('PDI', 'lobo_PDI'), ('X', 'lobo_X_end')]:
    L = pd.read_csv(OUT / (f + '.csv')).set_index('batch'); res[k] = L.y - L.med
Rres = pd.DataFrame(res).dropna(); C = Rres.corr().values
rng = np.random.default_rng(0); Cb = []
for _ in range(2000):
    i = rng.integers(0, len(Rres), len(Rres)); Cb.append(Rres.iloc[i].corr().values)
Cb = np.array(Cb)
out = dict(n_batches=len(Rres), corr=Rres.corr().round(3).to_dict(),
           corr_ci95={f'{a}-{b}': [float(np.nanpercentile(Cb[:, i, j], 2.5)), float(np.nanpercentile(Cb[:, i, j], 97.5))]
                      for i, a in enumerate(Rres.columns) for j, b in enumerate(Rres.columns) if i < j})
def rows(spec): return recipe_frame(D, spec)      # normalized levels (x ref, dT in K) -> prepared plant-unit rows
lim = limits()
def p3(R, corr=None, nsim=400):
    S = min(len(B[k].chain) for k in lim)
    M = {k: np.asarray(B[k].predict(R, sigma=False, rng=np.random.default_rng(3)) if k != 'X' else B[k].predict(R, sigma=False))[:S] for k in lim}
    s = {k: B[k].chain[:S, -1] for k in lim}
    if corr is None:
        p = np.ones((S, len(R)))
        for k, (d, l) in lim.items():
            z = (l - M[k]) / s[k][:, None]; p *= norm.cdf(z) if d == 'le' else norm.cdf(-z)
        return p.mean(0)
    Lc = np.linalg.cholesky(corr); r = np.random.default_rng(11); p = np.zeros(len(R))
    for _ in range(nsim):
        e = r.normal(size=(S, 3)) @ Lc.T; ok = np.ones((S, len(R)), bool)
        for j, (k, (d, l)) in enumerate(lim.items()):
            y = M[k] + s[k][:, None] * e[:, [j]]; ok &= (y <= l) if d == 'le' else (y >= l)
        p += ok.mean(0)
    return p / nsim
spec = [PRESENT, PROPOSED]
R = rows(spec); pi = p3(R); pcor = p3(R, C)
P4 = p4_lookup(grid_keys(R))
out.update(present=dict(P3_indep=pi[0], P3_corr=pcor[0], P4_grid=P4[0], P4_corr=P4[0] * pcor[0] / pi[0]),
           proposed=dict(P3_indep=pi[1], P3_corr=pcor[1], P4_grid=P4[1], P4_corr=P4[1] * pcor[1] / pi[1]))
dT = [0, 1, 2, 3, 5, 7, 9]; Rh = rows([PROPOSED[:4] + (PROPOSED[4] + d,) for d in dT]); ph = p3(Rh)
Ra = st.load()[0]
# rho_s depends on the private reference temperature: only qualitative flags are written, never rho_s values or ranges
out['heat'] = dict(dT_K=dT, P3=ph.round(3).tolist(),
                   rho_s_above_all_production_batches=[bool(v) for v in Rh.rho_s.values > Ra[Ra.pilot == 0].rho_s.max()],
                   rho_s_above_all_calibration_batches=[bool(v) for v in Rh.rho_s.values > Ra.rho_s.max()])
print(json.dumps(out, indent=1, default=float)); json.dump(out, open(RES / 'e13_corr_heat.json', 'w'), indent=1, default=float)
