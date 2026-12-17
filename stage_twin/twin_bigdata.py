"""Large synthetic data set from the stage-wise grey-box model at production scale: 50 000 recipes by Latin hypercube over all ten levers inside the tested
ranges, in chunks of 5000; per recipe the posterior-predictive medians and 5th/95th percentiles of D_z, PDI, X, product D_z,
viscosity and T_g and the probability of meeting each and all four specification items (700 posterior draws, common random numbers).
Levers are sampled and written in normalized units (x ref, fraction of the plant range, dT in K) and converted to plant units
with private_constants.py. Output: out/twin_synthetic.csv"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import stage_twin as st, forward as fw, private_constants as pc
from scipy.stats import qmc
OUT = st.HERE + '/out/'
N, CH, THIN = int(sys.argv[1]) if len(sys.argv) > 1 else 50000, 5000, 2
D, _ = st.load(); B = fw.load_blocks(D=D)
for k in B: B[k].chain = B[k].chain[::THIN]
ref = D[D.batch == 'B12'].copy(); pc.set_levers(ref, t_shot_rel=1.0, N_seed_rel=1.0, dT_seed_mean20_K=0.0)
LEV = [('SP0_rel', 2 / 3, 4 / 3), ('SPaq_rel', 0.4, 1.4), ('DFaq_rel', 1.0, 2.0), ('DF_shot_frac', 0.0, 1.0), ('t_shot_rel', 4 / 7, 19 / 14),
       ('N_seed_rel', 5 / 7, 1.0), ('dT_seed_mean20_K', -4.5, 0.5), ('seed_ext_frac', 0.0, 1.0), ('KCl_frac', 0.0, 1.0), ('feed_rel', 1.0, 7 / 6)]


def lean(R, seed=7):
    R = fw.prepare(R).reset_index(drop=True); N_ = len(R)
    for c in ['lump_pct', 'X_end', 'Tg', 'Dz_end', 'PDI_end']:
        if c not in R: R[c] = np.nan
    rng = np.random.default_rng(seed)
    n = min(len(B[k].chain) for k in ['Dz', 'PDI', 'X', 'strip', 'visc', 'Tg'])
    e = rng.normal(size=(n, 6))
    zD = B['Dz'].predict(R, sigma=False)[:n] + e[:, 0:1] * B['Dz'].chain[:n, -1:]
    zP = B['PDI'].predict(R, sigma=False)[:n] + e[:, 1:2] * B['PDI'].chain[:n, -1:]
    xc = B['X'].chain[:n]; spt = ((R.SP0.values + R.SPaq.values) / pc.ref('SPtot_phm'))[None, :]
    X = np.minimum(100 - np.exp(xc[:, 0:1]) * spt ** (-xc[:, 3:4]) * np.exp(-xc[:, 1:2] * (R.t_cook.values[None, :] - st.t_cook_ref())) + e[:, 2:3] * xc[:, -1:], 100.0)
    g = B['strip'].chain[:n]; Dz = np.exp(zD)
    Df = Dz * np.exp(g[:, 0:1] + g[:, 1:2] * np.log(Dz / pc.size('Dz_strip_centre_nm')) + e[:, 3:4] * g[:, 2:3])
    v = B['visc'].chain[:n]; w = pc.spec('eta_eval_solids_pct') / 100; phi = w / (w + (1 - w) / 0.997 * 0.98)
    pe = np.minimum(phi * (1 + v[:, 0:1] / (Df / 2)) ** 3, v[:, 1:2] * 0.999)
    visc = np.exp(np.log(st.ETA_W) - 2.5 * v[:, 1:2] * np.log(1 - pe / v[:, 1:2]) + e[:, 4:5] * v[:, 2:3])
    tg = B['Tg'].chain[:n]; T = np.empty((n, N_))
    for i in range(n):
        Ri = R[['St', 'BD', 'AA', 'IA0', 'IA_late'] + st.minor_cols()].copy(); Ri['X_end'] = X[i]
        T[i] = B['Tg'].fox(Ri, tg[i, 1]) + tg[i, 0] + e[i, 5] * tg[i, 2]
    return dict(Dz=Dz, PDI=np.exp(zP), X=X, Dz_prod=Df, visc=visc, Tg=T)


U = qmc.LatinHypercube(d=len(LEV), seed=23).random(N)
parts = []; t0 = time.time()
for c0 in range(0, N, CH):
    u = U[c0:c0 + CH]; R = pd.concat([ref] * len(u), ignore_index=True)
    rel = {k: lo + u[:, j] * (hi - lo) for j, (k, lo, hi) in enumerate(LEV)}; pc.set_levers(R, **rel)
    o = lean(R, seed=7)
    P = pd.DataFrame(rel)
    for k, a in o.items():
        q = np.percentile(a, [5, 50, 95], axis=0); P[k + '_p05'], P[k + '_med'], P[k + '_p95'] = q
    dz, pdi, xx, vi = pc.spec('Dz_nm'), pc.spec('PDI'), pc.spec('X_pct'), pc.spec('eta_mPas')
    P['P_Dz'] = (o['Dz'] <= dz).mean(0); P['P_PDI'] = (o['PDI'] <= pdi).mean(0); P['P_X'] = (o['X'] >= xx).mean(0)
    P['P_visc'] = (o['visc'] <= vi).mean(0)
    P['P_all4'] = ((o['Dz'] <= dz) & (o['PDI'] <= pdi) & (o['X'] >= xx) & (o['visc'] <= vi)).mean(0)
    P['P_three'] = ((o['Dz'] <= dz) & (o['PDI'] <= pdi) & (o['X'] >= xx)).mean(0)
    parts.append(pc.spec_columns(P)); print(f'{c0 + len(u)} recipes, {time.time() - t0:.0f}s', flush=True)
S = pd.concat(parts, ignore_index=True); S.to_csv(OUT + 'twin_synthetic.csv', index=False)
print('saved', S.shape)
