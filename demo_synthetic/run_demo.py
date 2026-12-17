"""Run the workflow of the article on the SYNTHETIC batches (synthetic_batches.csv), without config/private_constants.json:
  1. calibration of the D_z, PDI, lump (pilot) and conversion blocks of stage_twin.py (adaptive Metropolis, cut calibration);
  2. nested leave-one-batch-out (LOBO) prediction of D_z, PDI and X against the same-scale mean;
  3. recipe guide: P(D_z <= D_spec, PDI <= PDI_spec, X >= X_spec) on the 192-recipe grid of design.py at production scale
     (viscosity, T_g, pH and the stripping block are not part of the demo: they need QC-station data).
All references are 1 (demo_common.py). Short chains by default: python run_demo.py [NIT=4000]. Outputs in demo_synthetic/out/.
The numbers illustrate the workflow only; they are not the results of the article."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # also runs under python -I
import time, itertools, zlib
import numpy as np, pandas as pd
from demo_common import *

NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
os.makedirs(OUT, exist_ok=True)
t0 = time.time()
S = pd.read_csv(CSV)
D = model_frame(S)
D['t_shot'] = S.t_shot_rel.values * pc.ref('t_shot_min')          # NaN = not logged -> latent in the PDI block
SPEC = dict(Dz=pc.spec('Dz_nm'), PDI=pc.spec('PDI'), X=pc.spec('X_pct'))


def fit_all(tr, seed=0):
    f = {'Dz': st.DzBlock().fit(tr, n=NIT, seed=seed + 1), 'PDI': st.PDIBlock(tr, True).fit(tr, n=NIT, seed=seed + 2)}
    trp = tr[tr.pilot == 1].reset_index(drop=True)
    f['lump'] = st.LumpBlock().fit(trp, n=NIT, seed=seed + 3)
    f['X'] = st.XBlock(lump=f['lump']).fit(tr, n=NIT, seed=seed + 4)
    return f


# ---------------------------------------------------------------- 1. calibration on all 14 synthetic batches
F = fit_all(D)
true = pd.read_csv(os.path.join(HERE, 'synthetic_true_parameters.csv'))
rows = []
for b, blk in F.items():
    sm = st.summary(blk.chain, blk.names); sm.insert(0, 'block', b); sm['acc'] = blk.acc
    sm = pc.params_public(sm, loc_cols=('p05', 'median', 'p95'))   # normalized parameter units (d0_rel_spec, t_shot_*_rel, ...)
    tv = true[true.block == b].set_index('param').true_value
    sm['true_value'] = sm.param.map(tv)
    if b == 'PDI':                                                 # latent seed-shot times: true value from the synthetic table
        lat = S.set_index('batch').true_t_shot_rel_if_latent
        m = sm.param.str.startswith('t_shot_')
        sm.loc[m, 'true_value'] = [lat[p[7:].replace('_rel', '')] for p in sm.param[m]]
    sm['true_in_90'] = (sm.true_value >= sm.p05) & (sm.true_value <= sm.p95)
    rows.append(sm)
P = pd.concat(rows, ignore_index=True); P.to_csv(os.path.join(OUT, 'demo_posteriors.csv'), index=False)
print(f'== 1. calibration ({NIT} iterations per block, {time.time() - t0:.0f} s)')
pd.set_option('display.width', 200); print(P.round(3).to_string(index=False))

# ---------------------------------------------------------------- 2. nested LOBO vs same-scale mean
lob = []
for b in D.batch:
    tr = D[D.batch != b].reset_index(drop=True); te = D[D.batch == b].reset_index(drop=True); te2 = te.assign(lump_pct=np.nan)
    f = fit_all(tr, seed=zlib.crc32(b.encode()) % 1000)
    pr = {'Dz': np.exp(f['Dz'].predict(te)[:, 0]), 'PDI': np.exp(f['PDI'].predict(te)[:, 0]), 'X': f['X'].predict(te2)[:, 0]}
    for k, col in [('Dz', 'Dz_end'), ('PDI', 'PDI_end'), ('X', 'X_end')]:
        y = te[col].values[0]; same = tr[tr.scale == te.scale[0]][col].mean()
        lob.append(dict(batch=b, scale=te.scale[0], prop=k, y=y, model=np.median(pr[k]), lo=np.percentile(pr[k], 5), hi=np.percentile(pr[k], 95), mean=same))
L = pd.DataFrame(lob)
for c in ('y', 'model', 'lo', 'hi', 'mean'): L[c] = L[c] / L.prop.map(pc.spec_unit)      # D_z, PDI in x spec (as the article)
L.to_csv(os.path.join(OUT, 'demo_lobo.csv'), index=False)
L['e_model'] = (L.model - L.y).abs(); L['e_mean'] = (L['mean'] - L.y).abs(); L['in90'] = (L.y >= L.lo) & (L.y <= L.hi)
Ls = L.groupby('prop').agg(MAE_model=('e_model', 'mean'), MAE_same_scale_mean=('e_mean', 'mean'), cover90=('in90', 'mean'), n=('y', 'size'))
Ls['ratio'] = Ls.MAE_model / Ls.MAE_same_scale_mean
Ls.to_csv(os.path.join(OUT, 'demo_lobo_summary.csv'))
print(f'\n== 2. nested LOBO (14 folds, {time.time() - t0:.0f} s); D_z and PDI in specification units (x D_spec, x PDI_spec), X in %')
print(Ls.round(3).to_string())

# ---------------------------------------------------------------- 3. recipe guide on the design.py grid (production reference)
LEV = ['SP0_rel', 'SPaq_rel', 't_shot_rel', 'N_seed_rel', 'dT_seed_mean20_K']
GRID = [(2 / 3, 1.0, 4 / 3), (0.4, 0.7, 1.0, 1.3), (4 / 7, 6 / 7, 1.0, 8 / 7), (5 / 7, 1.0), (-4.0, 0.0)]
g = np.array(list(itertools.product(*GRID)), float)
R = pd.DataFrame({k: g[:, j] for j, k in enumerate(LEV)})
for k, v in dict(DFaq_rel=1.0, DF_shot_frac=1.0, seed_ext_frac=0.0, KCl_frac=0.0, feed_rel=1.0, S0_rel=1.0).items(): R[k] = v
R.insert(0, 'scale', 'prod'); R.insert(0, 'batch', [f'G{i}' for i in range(len(R))])
GR = model_frame(R); GR['t_shot'] = R.t_shot_rel.values * pc.ref('t_shot_min'); GR['lump_pct'] = np.nan
rng = np.random.default_rng(21)
zD = F['Dz'].predict(GR, rng=rng); zP = F['PDI'].predict(GR, rng=rng); X = np.minimum(F['X'].predict(GR, rng=rng), 100.0)
n = min(len(zD), len(zP), len(X))
ok = (np.exp(zD[:n]) <= SPEC['Dz']) & (np.exp(zP[:n]) <= SPEC['PDI']) & (X[:n] >= SPEC['X'])
G = R[LEV].copy(); G['Dz_med_rel_spec'] = np.median(np.exp(zD), 0) / SPEC['Dz']; G['PDI_med_rel_spec'] = np.median(np.exp(zP), 0) / SPEC['PDI']
G['X_med'] = np.median(X, 0); G['P_three'] = ok.mean(0); G['MC_SE'] = np.sqrt(G.P_three * (1 - G.P_three) / n)
G = G.sort_values('P_three', ascending=False); G.to_csv(os.path.join(OUT, 'demo_recipe_guide.csv'), index=False)
print(f'\n== 3. recipe guide, 192 recipes ({time.time() - t0:.0f} s); top 8 and the reference recipe')
print(G.head(8).round(3).to_string(index=False))
print(G[np.isclose(G[LEV[:4]], 1).all(axis=1) & np.isclose(G.dT_seed_mean20_K, 0)].round(3).to_string(index=False))
print(f'\ndone in {time.time() - t0:.0f} s; outputs in {OUT}')
