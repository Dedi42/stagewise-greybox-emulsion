"""Model-generated data: (1) response maps over three lever pairs at the production reference recipe (21 x 21 grids), (2) a Latin-hypercube
sample of 3000 recipes over all ten levers inside the ranges already run, with posterior-median predictions, spec probabilities and a
global sensitivity (standardized rank regression).  Posterior predictive with batch-to-batch scatter, common draws for all recipes.
Levers in normalized units (x ref, fraction of the plant range, dT in K), converted with private_constants.py.
Output: out/maps_prod.npz, out/lhs_twin.csv, out/lhs_sensitivity.csv"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import stage_twin as st, forward as fw, private_constants as pc
from scipy.stats import qmc, rankdata
OUT = st.HERE + '/out/'
D, _ = st.load(); B = fw.load_blocks(D=D)
ref = D[D.batch == 'B12'].copy(); pc.set_levers(ref, t_shot_rel=1.0, N_seed_rel=1.0, dT_seed_mean20_K=0.0)


def lean(R, seed=7):
    """posterior predictive of D_z, PDI, X, product D_z, viscosity (mid-window solids), T_g for recipe rows; common random numbers per draw"""
    R = fw.prepare(R).reset_index(drop=True); N = len(R)
    for c in ['lump_pct', 'X_end', 'Tg', 'Dz_end', 'PDI_end']:
        if c not in R: R[c] = np.nan
    rng = np.random.default_rng(seed)
    n = min(len(B['Dz'].chain), len(B['PDI'].chain), len(B['X'].chain), len(B['strip'].chain), len(B['visc'].chain), len(B['Tg'].chain))
    e = rng.normal(size=(n, 6))                        # one noise draw per posterior draw, shared by all recipes (smooth maps)
    zD = B['Dz'].predict(R, sigma=False)[:n] + e[:, 0:1] * B['Dz'].chain[:n, -1:]
    zP = B['PDI'].predict(R, sigma=False)[:n] + e[:, 1:2] * B['PDI'].chain[:n, -1:]
    xc = B['X'].chain[:n]; spt = ((R.SP0.values + R.SPaq.values) / pc.ref('SPtot_phm'))[None, :]
    X = 100 - np.exp(xc[:, 0:1]) * spt ** (-xc[:, 3:4]) * np.exp(-xc[:, 1:2] * (R.t_cook.values[None, :] - st.t_cook_ref())) + e[:, 2:3] * xc[:, -1:]
    X = np.minimum(X, 100.0)
    g = B['strip'].chain[:n]; Dz = np.exp(zD)
    Df = Dz * np.exp(g[:, 0:1] + g[:, 1:2] * np.log(Dz / pc.size('Dz_strip_centre_nm')) + e[:, 3:4] * g[:, 2:3])
    v = B['visc'].chain[:n]; w = pc.spec('eta_eval_solids_pct') / 100; phi = w / (w + (1 - w) / 0.997 * 0.98)
    pe = np.minimum(phi * (1 + v[:, 0:1] / (Df / 2)) ** 3, v[:, 1:2] * 0.999)
    visc = np.exp(np.log(st.ETA_W) - 2.5 * v[:, 1:2] * np.log(1 - pe / v[:, 1:2]) + e[:, 4:5] * v[:, 2:3])
    tg = B['Tg'].chain[:n]; T = np.empty((n, N))
    for i in range(0, n):
        Ri = R.copy(); Ri['X_end'] = X[i]; T[i] = B['Tg'].fox(Ri, tg[i, 1]) + tg[i, 0] + e[i, 5] * tg[i, 2]
    return dict(Dz=Dz, PDI=np.exp(zP), X=X, Dz_prod=Df, visc=visc, Tg=T)


def summarize(o):
    dz, pdi, xx, vi = pc.spec('Dz_nm'), pc.spec('PDI'), pc.spec('X_pct'), pc.spec('eta_mPas')
    ok = (o['Dz'] <= dz) & (o['PDI'] <= pdi) & (o['X'] >= xx) & (o['visc'] <= vi)
    s = {k + '_med': np.median(v, axis=0) for k, v in pc.spec_dict(o).items()}     # D_z, PDI, viscosity in x spec
    s['P_all4'] = ok.mean(0); s['P_three'] = ((o['Dz'] <= dz) & (o['PDI'] <= pdi) & (o['X'] >= xx)).mean(0)
    s['P_PDI'] = (o['PDI'] <= pdi).mean(0)
    return s


# ---------------------------------------------------------------- (1) maps
PAIRS = [('SP0_rel', (2 / 3, 4 / 3), 't_shot_rel', (4 / 7, 19 / 14)), ('dT_seed_mean20_K', (-4.5, 0.5), 'SPaq_rel', (0.4, 1.4)),
         ('DFaq_rel', (1.0, 2.0), 'SPaq_rel', (0.4, 1.4))]
maps = {}
for xa, (a0, a1), xb, (b0, b1) in PAIRS:
    ga, gb = np.linspace(a0, a1, 21), np.linspace(b0, b1, 21)
    A_, B_ = np.meshgrid(ga, gb)
    R = pd.concat([ref] * A_.size, ignore_index=True); pc.set_levers(R, **{xa: A_.ravel(), xb: B_.ravel()})
    s = summarize(lean(R))
    maps[f'{xa}__{xb}'] = dict(x=ga, y=gb, **{k: v.reshape(A_.shape) for k, v in s.items()})
    print('map', xa, xb, 'PDI range (x PDI_spec)', np.round([s['PDI_med'].min(), s['PDI_med'].max()], 3), 'P range', np.round([s['P_all4'].min(), s['P_all4'].max()], 2))
np.savez(OUT + 'maps_prod.npz', **{f'{k}__{kk}': vv for k, v in maps.items() for kk, vv in v.items()})

# ---------------------------------------------------------------- (2) LHS over all ten levers (tested ranges)
LEV = [('SP0_rel', 2 / 3, 4 / 3), ('SPaq_rel', 0.4, 1.4), ('DFaq_rel', 1.0, 2.0), ('DF_shot_frac', 0.0, 1.0), ('t_shot_rel', 4 / 7, 19 / 14),
       ('N_seed_rel', 5 / 7, 1.0), ('dT_seed_mean20_K', -4.5, 0.5), ('seed_ext_frac', 0.0, 1.0), ('KCl_frac', 0.0, 1.0), ('feed_rel', 1.0, 7 / 6)]
U = qmc.LatinHypercube(d=len(LEV), seed=11).random(3000)
R = pd.concat([ref] * len(U), ignore_index=True)
rel = {k: lo + U[:, j] * (hi - lo) for j, (k, lo, hi) in enumerate(LEV)}; pc.set_levers(R, **rel)
s = summarize(lean(R))
L = pd.DataFrame(rel)
for k, v in s.items(): L[k] = v
L.to_csv(OUT + 'lhs_twin.csv', index=False)
# global sensitivity: standardized rank regression coefficients (SRRC) of each output on the ten levers
Xr = np.column_stack([rankdata(L[k]) for k, _, _ in LEV]); Xr = (Xr - Xr.mean(0)) / Xr.std(0)
rows = []
for y in ['PDI_med', 'Dz_med', 'X_med', 'visc_med', 'Tg_med', 'Dz_prod_med', 'P_all4']:
    yr = rankdata(L[y]); yr = (yr - yr.mean()) / yr.std()
    b, *_ = np.linalg.lstsq(Xr, yr, rcond=None); r2 = 1 - np.sum((yr - Xr @ b) ** 2) / np.sum(yr ** 2)
    rows.append(dict(output=y, R2_rank=r2, **{k: b[j] for j, (k, _, _) in enumerate(LEV)}))
S = pd.DataFrame(rows); S.to_csv(OUT + 'lhs_sensitivity.csv', index=False)
print(S.round(2).to_string(index=False))
