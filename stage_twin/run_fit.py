"""Calibrate all blocks on all batches, then fully nested leave-one-batch-out (each fold refits the MCMC without the batch).
Baseline: same-scale mean of the other batches (LOBO). Outputs in out/."""
import numpy as np, pandas as pd, os, sys, time, json, zlib
import stage_twin as st, private_constants as pc
OUT = st.HERE + '/out/'; os.makedirs(OUT, exist_ok=True)
D, Q = st.load()
D.loc[D.batch == 'B8', 'Tg'] = -1.67              # QC deodorised Tg (only Tg record for B8)
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000

# viscosity data set: every QC station row with solids, viscosity and size + pilot DOE
V = Q[['batch', 'station', 'solids', 'visc', 'Dz']].dropna().copy()
V = V[~((V.batch == 'B6') & (V.station == 'AC')) & (V.batch != 'B2')]
pv = D[D.visc_end.notna()][['batch', 'SC_end', 'visc_end', 'Dz_end']].rename(columns={'SC_end': 'solids', 'visc_end': 'visc', 'Dz_end': 'Dz'})
pv['station'] = 'pilot'; V = pd.concat([V, pv], ignore_index=True)
V.to_csv(OUT + 'visc_set.csv', index=False)
# stripping data set: production batches with AC and a downstream size
S = D[D.Dz_AC.notna() & (D.Dz_FP.notna() | D.Dz_DO.notna())].copy()
QCall = Q.pivot_table(index='batch', columns='station', values='Dz')
Sx = pd.DataFrame({'batch': QCall.index, 'Dz_AC': QCall['AC'].values, 'Dz_FP': QCall['FP'].values, 'Dz_DO': QCall['DO'].values})
Sx = Sx[Sx.Dz_AC.notna() & (Sx.Dz_FP.notna() | Sx.Dz_DO.notna()) & (Sx.batch != 'B2')]

def lobo(block_fn, data, key='batch', n=NIT):
    rows = []
    for b in data[key].unique():
        tr = data[data[key] != b].reset_index(drop=True); te = data[data[key] == b].reset_index(drop=True)
        if block_fn(tr).y(tr)[np.isfinite(block_fn(tr).y(tr))].size < 3: continue
        blk = block_fn(tr).fit(tr, n=n, seed=zlib.crc32(str(b).encode()) % 1000)   # reproducible fold seed
        if not np.isfinite(blk.y(te)).any(): continue
        P = blk.predict(te)
        for j in range(len(te)):
            yj = blk.y(te)[j]
            if not np.isfinite(yj): continue
            rows.append(dict(batch=b, idx=j, y=yj, med=np.median(P[:, j]), lo=np.percentile(P[:, j], 5), hi=np.percentile(P[:, j], 95)))
    return pd.DataFrame(rows)

def scale_mean_lobo(data, ycol, transform=lambda v: v):
    rows = []
    for i, r in data.iterrows():
        if not np.isfinite(r[ycol]): continue
        o = data[(data.batch != r.batch) & (data.scale == r.scale)][ycol].dropna()
        rows.append(dict(batch=r.batch, y=transform(r[ycol]), mean=transform(o.mean()) if len(o) else np.nan))
    return pd.DataFrame(rows)

blocks = {
    'Dz_reactor': (lambda d: st.DzBlock(), D),
    'PDI': (lambda d: st.PDIBlock(d, free_scale=True), D),
    'PDI_physscale': (lambda d: st.PDIBlock(d, free_scale=False), D),
    'lump': (lambda d: st.LumpBlock(), D[D.pilot == 1].reset_index(drop=True)),
    'Tg': (lambda d: st.TgBlock(), D),
    'pH_AC': (lambda d: st.PHBlock(), D),
    'visc': (lambda d: st.ViscBlock(), V),
    'strip': (lambda d: st.StripBlock(), Sx),
}
res = {}; fits = {}
for name, (fn, data) in blocks.items():
    t0 = time.time()
    blk = fn(data).fit(data, n=NIT)
    fits[name] = blk
    sm = pc.params_public(st.summary(blk.chain, blk.names), loc_cols=('p05', 'median', 'p95'), block=name)   # normalized, as Table S3
    sm['acc'] = blk.acc; sm.to_csv(OUT + f'post_{name}.csv', index=False)
    print(f'== {name}  acc {blk.acc:.2f}  ({time.time() - t0:.0f}s)'); print(sm.round(4).to_string(index=False))
    if name == 'Tg': continue                      # Tg LOBO is run after X: the held-out batch uses its predicted X
    L = lobo(fn, data); L.to_csv(OUT + f'lobo_{name}.csv', index=False); res[name] = L
    print(f'   LOBO done ({time.time() - t0:.0f}s)')
# X block needs the lump block (pilot lumps measured; missing lumps predicted)
xb = st.XBlock(lump=fits['lump']).fit(D, n=NIT); fits['X_end'] = xb
sm = st.summary(xb.chain, xb.names); sm.to_csv(OUT + 'post_X_end.csv', index=False); print('== X_end'); print(sm.round(4).to_string(index=False))
rows = []
for b in D.batch:
    tr = D[D.batch != b].reset_index(drop=True); te = D[D.batch == b].reset_index(drop=True)
    if not np.isfinite(te.X_end.values[0]): continue
    trp = tr[tr.pilot == 1].reset_index(drop=True)
    lb = st.LumpBlock().fit(trp, n=NIT, seed=3)
    te2 = te.copy(); te2['lump_pct'] = np.nan          # held-out batch: its lump is predicted, not measured
    blk = st.XBlock(lump=lb).fit(tr, n=NIT, seed=4); P = blk.predict(te2)[:, 0]
    rows.append(dict(batch=b, idx=0, y=te.X_end.values[0], med=np.median(P), lo=np.percentile(P, 5), hi=np.percentile(P, 95)))
res['X_end'] = pd.DataFrame(rows); res['X_end'].to_csv(OUT + 'lobo_X_end.csv', index=False)
# Tg LOBO without leakage: the held-out batch's Fox composition uses its LOBO-predicted conversion, not the measured X_end
XL = res['X_end'].set_index('batch').med
def tg_fn(d): return st.TgBlock()
rows = []
for b in D.batch:
    te = D[D.batch == b].reset_index(drop=True)
    if not np.isfinite(te.Tg.values[0]): continue
    tr = D[D.batch != b].reset_index(drop=True); blk = st.TgBlock().fit(tr, n=NIT, seed=zlib.crc32(str(b).encode()) % 1000)
    te2 = te.copy(); te2['X_end'] = XL.get(b, te.X_end.values[0])
    P = blk.predict(te2)[:, 0]
    rows.append(dict(batch=b, idx=0, y=te.Tg.values[0], med=np.median(P), lo=np.percentile(P, 5), hi=np.percentile(P, 95)))
res['Tg'] = pd.DataFrame(rows); res['Tg'].to_csv(OUT + 'lobo_Tg.csv', index=False)
import pickle; pickle.dump({k: (v.names, v.chain) for k, v in fits.items()}, open(OUT + 'posteriors.pkl', 'wb'))
print('saved')
