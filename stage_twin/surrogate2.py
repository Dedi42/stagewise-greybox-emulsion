"""Emulator on the large synthetic data set of the grey-box model and inverse recipe search for engineers.
- trains gradient-boosting emulators on 100 000 model-generated recipes (out/twin_synthetic.csv) for PDI, D_z, X, viscosity, P(all four), P(three);
  fidelity on held-out synthetic recipes;
- inverse search: for every subset of 1-3 levers (others at the present recipe), 3000 candidates each, keep the best by P(all four);
- engineering tables: top recipes by number of levers changed.
D_z, PDI and viscosity are in specification units (x D_spec, x PDI_spec, x eta_spec), as written by twin_bigdata.py.
Outputs: out/emulator_fidelity.csv, out/inverse_by_levers.csv"""
import os, sys, itertools, warnings
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error
OUT = os.path.dirname(os.path.abspath(__file__)) + '/out/'
S = pd.read_csv(OUT + 'twin_synthetic.csv')
# levers in normalized units, as written by twin_bigdata.py (x ref, fraction of the plant range, dT in K from T_ref)
LEV = ['SP0_rel', 'SPaq_rel', 'DFaq_rel', 'DF_shot_frac', 't_shot_rel', 'N_seed_rel', 'dT_seed_mean20_K', 'seed_ext_frac', 'KCl_frac', 'feed_rel']
LO = dict(SP0_rel=2 / 3, SPaq_rel=0.4, DFaq_rel=1.0, DF_shot_frac=0.0, t_shot_rel=4 / 7, N_seed_rel=5 / 7, dT_seed_mean20_K=-4.5, seed_ext_frac=0, KCl_frac=0, feed_rel=1.0)
HI = dict(SP0_rel=4 / 3, SPaq_rel=1.4, DFaq_rel=2.0, DF_shot_frac=1.0, t_shot_rel=19 / 14, N_seed_rel=1.0, dT_seed_mean20_K=0.5, seed_ext_frac=1, KCl_frac=1, feed_rel=7 / 6)
PRES = dict(SP0_rel=1.0, SPaq_rel=1.0, DFaq_rel=1.0, DF_shot_frac=1.0, t_shot_rel=1.0, N_seed_rel=1.0, dT_seed_mean20_K=0.0, seed_ext_frac=0, KCl_frac=0, feed_rel=1.0)
TG = {'PDI_med': True, 'Dz_med': True, 'X_med': False, 'visc_med': True, 'P_all4': False, 'P_three': False}
rng = np.random.default_rng(1); idx = rng.permutation(len(S)); ntr = int(0.9 * len(S)); tr, te = idx[:ntr], idx[ntr:]
X = S[LEV].values; M, rows = {}, []
for y, lg in TG.items():
    yy = np.log(S[y].values) if lg else S[y].values
    m = HistGradientBoostingRegressor(max_iter=1500, learning_rate=0.05, max_leaf_nodes=63, random_state=0).fit(X[tr], yy[tr])
    p = m.predict(X[te]); pn = np.exp(p) if lg else p
    rows.append(dict(output=y, n_train=len(tr), R2_test=r2_score(yy[te], p), MAE_test=mean_absolute_error(S[y].values[te], pn))); M[y] = m
F = pd.DataFrame(rows); F.to_csv(OUT + 'emulator_fidelity.csv', index=False); print(F.round(4).to_string(index=False))


def emu(C):
    out = C.copy()
    for y, lg in TG.items():
        p = M[y].predict(C[LEV].values); out[y.replace('_med', '')] = np.exp(p) if lg else (np.clip(p, 0, 1) if y.startswith('P_') else p)
    return out


base = emu(pd.DataFrame([PRES]))
print('present recipe (emulator):', base[['PDI', 'Dz', 'X', 'visc', 'P_all4', 'P_three']].round(3).to_dict('records')[0])
res = []
for r in (1, 2, 3):
    for sub in itertools.combinations(LEV, r):
        C = pd.DataFrame([PRES] * 3000)
        for k in sub: C[k] = rng.uniform(LO[k], HI[k], 3000)
        E = emu(C); b = E.sort_values('P_all4', ascending=False).iloc[0]
        res.append(dict(n_levers=r, levers=' + '.join(sub), **{k: round(b[k], 3) for k in LEV},
                        PDI=b.PDI, Dz=b.Dz, X=b.X, visc=b.visc, P_all4=b.P_all4, P_three=b.P_three))
I = pd.DataFrame(res).sort_values('P_all4', ascending=False); I.to_csv(OUT + 'inverse_by_levers.csv', index=False)
for r in (1, 2, 3):
    print(f'--- best with {r} lever(s) changed'); print(I[I.n_levers == r].head(5)[['levers', 'P_all4', 'P_three', 'PDI', 'Dz', 'X', 'visc'] + LEV].round(3).to_string(index=False))
