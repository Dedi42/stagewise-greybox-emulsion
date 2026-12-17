"""E7 (additional analysis): chronological (prequential) replay of the plant history.
Batches in plant order PL1-PL7 (code P1-P7), B6-B12, then B13-B18 (logged shot time / seed temperature, as
stage_twin/sequential_update.py). At every step k (from 'pilot only' onward) the D_z, PDI and X submodels are refitted
(adaptive Metropolis, 20 000 iterations) on the first k batches only and:
  (1) the NEXT batch is predicted (one-step-ahead, as the engineer would have done), against the running same-scale mean
      (pilot mean for the first production batch);
  (2) P3, the probability of meeting D_z <= D_spec, PDI <= PDI_spec, X >= X_spec (three reactor items), is computed on the
      192-recipe grid, and the rank of the finally recommended recipe x* (one-shot SP 1.33, fed SP 0.70, seed shot 0.57,
      agitation 1.00 x ref, dT = 0 K) is recorded: when would the framework first have pointed to it?
Lump block: fitted once on the pilot batches (all pilot batches precede production).
Output: analyses/out/e7_prequential_*.csv (D_z and PDI in specification units, recipes in normalized levels)."""
import numpy as np, pandas as pd, sys, zlib
from common_analyses import RES, st, pc, GRID, LEV, PRESENT, PROPOSED, recipe_frame, external_frame, dT_logged
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D, _ = st.load(); E = external_frame(); ref = D[D.batch == 'B12'].iloc[0]
new = []
for r in E.itertuples():
    x = ref.copy(); x['batch'] = r.B; x['t_shot'] = r.t_shot_logged if np.isfinite(r.t_shot_logged) else np.nan
    x['kd_seed'] = st.kd_ratio(float(dT_logged(r.T_mean20_logged))) if np.isfinite(r.T_mean20_logged) else 1.0
    x['rpm_seed'] = pc.ref('rpm_seed'); x['Dz_end'] = r.Dz; x['PDI_end'] = r.PDI; x['X_end'] = r.X; x['lump_pct'] = np.nan; new.append(x)
A = pd.concat([D, pd.DataFrame(new)], ignore_index=True)
A['rho_s'] = A.SP0 * A.kd_seed; A['theta'] = [st.theta_mix(s, rr) for s, rr in zip(A.scale, A.rpm_seed)]
order = [f'P{i}' for i in range(1, 8)] + [f'B{i}' for i in range(6, 19)]
A = A.set_index('batch').loc[order].reset_index()
lump = st.LumpBlock().fit(A[A.pilot == 1].reset_index(drop=True), n=NIT, seed=3)
G = recipe_frame(D, GRID)
xs = GRID.index(PROPOSED); xr = GRID.index(PRESENT)
DZS, PDIS, XS = pc.spec('Dz_nm'), pc.spec('PDI'), pc.spec('X_pct')
rows, ranks = [], []
for k in range(7, len(order)):
    tr = A.iloc[:k].reset_index(drop=True); te = A.iloc[k:k + 1].reset_index(drop=True); nb = te.batch[0]
    sd = zlib.crc32(nb.encode()) % 1000
    fz = st.DzBlock().fit(tr, n=NIT, seed=sd); fp = st.PDIBlock(tr, True).fit(tr, n=NIT, seed=sd + 1)
    fx = st.XBlock(lump=lump).fit(tr, n=NIT, seed=sd + 2)
    rng = np.random.default_rng(sd)
    pz = np.exp(fz.predict(te, rng=rng)[:, 0]); pp = np.exp(fp.predict(te, rng=rng)[:, 0]); px = np.minimum(fx.predict(te, rng=rng)[:, 0], 100)
    same = tr[tr.pilot == te.pilot[0]]; same = same if len(same) else tr
    for prop, col, p, logm in [('Dz', 'Dz_end', pz, True), ('PDI', 'PDI_end', pp, True), ('X', 'X_end', px, False)]:
        y = te[col][0]
        if not np.isfinite(y): continue
        mean = np.exp(np.log(same[col].dropna()).mean()) if logm else same[col].dropna().mean()
        rows.append(dict(step=k, trained_on=f'{order[0]}..{order[k - 1]}', next_batch=nb, property=prop, y=y, pred_med=np.median(p),
                         lo90=np.percentile(p, 5), hi90=np.percentile(p, 95), running_mean=mean))
    n = min(len(fz.chain), len(fp.chain), len(fx.chain)); r2 = np.random.default_rng(1)
    gz = np.exp(fz.predict(G, rng=r2)[:n]); gp = np.exp(fp.predict(G, rng=r2)[:n]); gx = np.minimum(fx.predict(G, rng=r2)[:n], 100)
    P3 = ((gz <= DZS) & (gp <= PDIS) & (gx >= XS)).mean(0)
    ranks.append(dict(step=k, trained_on_last=order[k - 1], n_batches=k, n_production=int((tr.pilot == 0).sum()),
                      P3_xstar=P3[xs], P3_reference=P3[xr], rank_xstar_of_192=int((P3 > P3[xs]).sum() + 1),
                      best_recipe=str(dict(zip(LEV, np.round(GRID[int(np.argmax(P3))], 3)))), P3_best=P3.max()))
    print(rows[-1]['next_batch'], ranks[-1], flush=True)
R = pd.DataFrame(rows); K = pd.DataFrame(ranks)
R['err_model'] = np.where(R.property == 'X', abs(R.pred_med - R.y), abs(R.pred_med / R.y - 1) * 100)
R['err_mean'] = np.where(R.property == 'X', abs(R.running_mean - R.y), abs(R.running_mean / R.y - 1) * 100)
R['in90'] = (R.y >= R.lo90) & (R.y <= R.hi90)
u = R.property.map(pc.spec_unit).astype(float)                  # D_z, PDI in x spec for the written table; X in %
for c in ('y', 'pred_med', 'lo90', 'hi90', 'running_mean'): R[c] = R[c] / u
R.to_csv(RES / 'e7_prequential_forecasts.csv', index=False); K.to_csv(RES / 'e7_prequential_decision.csv', index=False)
S = R.groupby('property').agg(n=('y', 'size'), err_model=('err_model', 'mean'), err_mean=('err_mean', 'mean'), cover90=('in90', 'mean'),
                              model_better_count=('err_model', lambda s: int((s.values < R.loc[s.index, 'err_mean'].values).sum())))
print(S.round(3).to_string()); S.to_csv(RES / 'e7_prequential_summary.csv')
print(K.round(3).to_string())
