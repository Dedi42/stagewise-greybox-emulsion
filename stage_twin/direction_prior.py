"""Direction test: (a) cluster bootstrap interval of the predictive Brier score, (b) Brier score of a prior-only predictive forecast
(blocks sampled from their priors: targets set to NaN, so the likelihood is flat), to show whether the data add skill beyond the
priors and the noise-induced shrinkage.  Output: out/direction_prior.json"""
import os, sys, json, zlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
import stage_twin as st
OUT = st.HERE + '/out/'
D, _ = st.load(); D.loc[D.batch == 'B8', 'Tg'] = -1.67
Dd = pd.read_csv(OUT + 'directional.csv'); a = Dd[Dd.above_noise.astype(bool)].copy()
a['up'] = (a.obs_change > 0).astype(float); a['anchor'] = a.pair.str.split(' vs ').str[1]
col = dict(PDI='PDI_end', Dz='Dz_end', X='X_end', lump='lump_pct')
rows = []
for _, r in a.iterrows():
    bB, bA = r.pair.split(' vs ')
    tr = D[~D.batch.isin([bA, bB])].reset_index(drop=True); te = D[D.batch.isin([bA, bB])].set_index('batch').loc[[bA, bB]].reset_index()
    tr0 = tr.copy()
    for c in col.values(): tr0[c] = np.nan                    # flat likelihood: MCMC samples the prior
    sd = zlib.crc32(r.pair.encode()) % 1000
    if r.property == 'PDI': blk = st.PDIBlock(tr0, True); blk.fit(tr0, n=20000, seed=sd); zz = te
    elif r.property == 'Dz': blk = st.DzBlock().fit(tr0, n=20000, seed=sd); zz = te
    elif r.property == 'lump': blk = st.LumpBlock().fit(tr0[tr0.pilot == 1].reset_index(drop=True), n=20000, seed=sd); zz = te
    else:
        lb = st.LumpBlock().fit(tr0[tr0.pilot == 1].reset_index(drop=True), n=20000, seed=sd)
        blk = st.XBlock(lump=lb).fit(tr0, n=20000, seed=sd + 1); zz = te.copy(); zz['lump_pct'] = np.nan
    zp = blk.predict(zz, sigma=True, rng=np.random.default_rng(7)); dp = zp[:, 1] - zp[:, 0]
    rows.append(dict(pair=r.pair, property=r.property, P_prior=float(np.mean(dp > 0))))
    print(rows[-1])
Pp = pd.DataFrame(rows); a = a.merge(Pp, on=['pair', 'property'])
brier_post = float(((a.P_increase - a.up) ** 2).mean()); brier_prior = float(((a.P_prior - a.up) ** 2).mean())
rng = np.random.default_rng(5); anchors = a.anchor.unique(); bp, bd = [], []
for _ in range(4000):
    s = pd.concat([a[a.anchor == k] for k in rng.choice(anchors, len(anchors))])
    bp.append(((s.P_increase - s.up) ** 2).mean()); bd.append(((s.P_increase - s.up) ** 2).mean() - ((s.P_prior - s.up) ** 2).mean())
res = dict(brier_predictive=brier_post, brier_predictive_ci=list(np.percentile(bp, [2.5, 97.5])), brier_prior_only=brier_prior,
           diff_post_minus_prior=brier_post - brier_prior, diff_ci=list(np.percentile(bd, [2.5, 97.5])),
           prior_sign_correct=int(((a.P_prior > 0.5) == (a.up == 1)).sum()), n=len(a))
print(json.dumps(res, indent=1)); json.dump(res, open(OUT + 'direction_prior.json', 'w'), indent=1)
a.to_csv(OUT + 'direction_prior_pairs.csv', index=False)
