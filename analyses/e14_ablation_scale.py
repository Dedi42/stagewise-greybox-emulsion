"""E14 (additional analysis).
(a) Ablation 'offsets only': slopes pinned at their prior means (SD 0.01); intercepts, pilot offsets and residual SD calibrated.
    Nested LOBO error ratio to the same-scale mean for Dz, PDI and X, against the full calibration (frozen LOBO files),
    plus full-data P3 of present/proposed and the rank of the proposed recipe among the 192 grid recipes (P3).
(b) Scale-specific radical-flux slope in PDI: production slope b_rho, pilot slope b_rho + d, d ~ N(0, 0.5);
    posterior of b_rho and P(PDI<=limit) of present/proposed at production. Frozen posteriors only read.
Output: analyses/out/e14_ablation_scale.json"""
import numpy as np, pandas as pd, json, sys, itertools, hashlib
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
from scipy.stats import norm
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); NIT = 20000
# slopes pinned at their prior means (plant units): b_df 0.35 per DF_aq,ref, k_c 6 per batch time (stage_twin/PRIORS_and_SOURCES.md)
PIN = {'PDI': {2: -1.2, 3: 1.0, 4: 0.5, 5: 0.5, 6: 0.35 / pc.ref('DFaq_phm'), 7: -0.1}, 'Dz': {2: 0.4, 3: 0.0, 4: np.log(40)}, 'X': {1: 6 / pc.t_end_min(), 3: 0.5}}
def pinned(cls, pin):
    class P(cls):
        def prior(self, t):
            lp = cls.prior(self, t)
            return lp + sum(-0.5 * ((t[i] - v) / 0.01) ** 2 for i, v in pin.items()) if np.isfinite(lp) else lp
    return P
PDIp, Dzp, Xp = pinned(st.PDIBlock, PIN['PDI']), pinned(st.DzBlock, PIN['Dz']), pinned(st.XBlock, PIN['X'])
def make(k, tr):
    if k == 'PDI': return PDIp(tr, True).fit(tr, n=NIT, seed=21)
    if k == 'Dz': return Dzp().fit(tr, n=NIT, seed=22)
    lb = st.LumpBlock().fit(tr[tr.pilot == 1].reset_index(drop=True), n=NIT, seed=23); return Xp(lump=lb).fit(tr, n=NIT, seed=24)
ycol = {'PDI': 'PDI_end', 'Dz': 'Dz_end', 'X': 'X_end'}; f = {'PDI': 'lobo_PDI', 'Dz': 'lobo_Dz_reactor', 'X': 'lobo_X_end'}
scale = dict(zip(D.batch, D.pilot))
out = {'lobo': {}}
for k in ['PDI', 'Dz', 'X']:
    rows = []
    for b in D.batch:
        tr = D[D.batch != b].reset_index(drop=True); te = D[D.batch == b].reset_index(drop=True)
        if not np.isfinite(te[ycol[k]].values[0]): continue
        te2 = te.copy(); te2['lump_pct'] = np.nan
        blk = make(k, tr); P = blk.predict(te2 if k == 'X' else te)[:, 0]; P = np.exp(P) if k != 'X' else P
        m = tr[tr.pilot == te.pilot.values[0]][ycol[k]].dropna().mean()
        rows.append(dict(batch=b, y=te[ycol[k]].values[0], abl=np.median(P), mean=m))
    R = pd.DataFrame(rows); L = pd.read_csv(OUT / (f[k] + '.csv')).set_index('batch')
    R['cal'] = [np.exp(L.med[b]) if k != 'X' else L.med[b] for b in R.batch]
    err = (lambda p: np.abs(p - R.y) / R.y) if k == 'Dz' else (lambda p: np.abs(p - R.y))
    e_a, e_c, e_m = err(R.abl), err(R.cal), err(R['mean'])
    rng = np.random.default_rng(1); bs = []
    for _ in range(4000):
        i = rng.integers(0, len(R), len(R)); bs.append((e_a.values[i] - e_c.values[i]).mean())
    uu = pc.spec('PDI') if k == 'PDI' else 1.0              # PDI differences in x PDI_spec (D_z relative, X in % points)
    out['lobo'][k] = dict(n=len(R), ratio_ablation=float(e_a.mean() / e_m.mean()), ratio_calibrated=float(e_c.mean() / e_m.mean()),
                          diff_abl_minus_cal=float((e_a - e_c).mean() / uu), ci95=[float(np.percentile(bs, 2.5) / uu), float(np.percentile(bs, 97.5) / uu)])
    print(k, out['lobo'][k], flush=True)
# full-data ablation fits -> P3 on the grid
grid = GRID; G = recipe_frame(D, grid)              # 192-recipe grid in normalized levels (x ref, dT in K)
lim = limits()
def p3(blocks):
    S = min(len(b.chain) for b in blocks.values()); p = np.ones((S, len(G)))
    for k, (d, l) in lim.items():
        b = blocks[k]; M = np.asarray(b.predict(G, sigma=False, rng=np.random.default_rng(3)) if k != 'X' else b.predict(G, sigma=False))[:S]
        z = (l - M) / b.chain[:S, -1][:, None]; p *= norm.cdf(z) if d == 'le' else norm.cdf(-z)
    return p.mean(0)
pres = grid.index(PRESENT); prop = grid.index(PROPOSED)
A = {k: make(k, D) for k in ['PDI', 'Dz', 'X']}; pa = p3(A)
Bf = fw.load_blocks(D=D); pf = p3({k: Bf[k] for k in lim})
rk = lambda p, i: int((p > p[i]).sum() + 1)
out['grid'] = dict(ablation=dict(P3_present=pa[pres], P3_proposed=pa[prop], rank_proposed=rk(pa, prop), best=[round(v, 3) for v in grid[int(pa.argmax())]]),
                   calibrated=dict(P3_present=pf[pres], P3_proposed=pf[prop], rank_proposed=rk(pf, prop)))
print(out['grid'], flush=True)
# (b) scale-specific radical-flux slope
class PDIs(st.PDIBlock):
    def __init__(self, D):
        super().__init__(D, True); self.names = self.names[:8] + ['d_rho_pilot'] + self.names[8:]; self.x0 = self.x0[:8] + [0.0] + self.x0[8:]
    def _base(self, t): return np.concatenate([t[:8], t[9:]])
    def prior(self, t): return st.PDIBlock.prior(self, self._base(t)) + st.norm_lp(t[8], 0, 0.5)
    def mu(self, t, D): return st.PDIBlock.mu(self, self._base(t), D) + t[8] * D.pilot.values * np.log(D.rho_s.values / pc.ref('SP0_phm'))
bS = PDIs(D).fit(D, n=NIT, seed=31)
pr = G.iloc[[pres, prop]].reset_index(drop=True)
full = bS.chain.copy(); bS.chain = np.delete(full, 8, axis=1); bS.names = [n for n in bS.names if n != 'd_rho_pilot']
M = bS.predict(pr, sigma=False, rng=np.random.default_rng(3)); s = bS.chain[:, -1]
pP = norm.cdf((np.log(pc.spec('PDI')) - M) / s[:, None]).mean(0)
Mf = Bf['PDI'].predict(pr, sigma=False, rng=np.random.default_rng(3)); pPf = norm.cdf((np.log(pc.spec('PDI')) - Mf) / Bf['PDI'].chain[:, -1][:, None]).mean(0)
q = lambda c: [float(np.median(c)), float(np.percentile(c, 5)), float(np.percentile(c, 95))]
out['scale_specific'] = dict(b_rho_production=q(full[:, 2]), b_rho_pilot=q(full[:, 2] + full[:, 8]), d=q(full[:, 8]),
                             P_PDI_present=pP[0], P_PDI_proposed=pP[1], P_PDI_present_frozen=pPf[0], P_PDI_proposed_frozen=pPf[1])
print(json.dumps(out, indent=1, default=float)); json.dump(out, open(RES / 'e14_ablation_scale.json', 'w'), indent=1, default=float)
