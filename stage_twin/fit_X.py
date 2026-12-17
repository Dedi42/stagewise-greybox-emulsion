"""Refit only the conversion block (with the initiator term) and its nested LOBO; update posteriors.pkl."""
import numpy as np, pandas as pd, pickle, sys
import stage_twin as st, forward as fw, private_constants as pc
OUT = st.HERE + '/out/'; NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D, _ = st.load(); P = pickle.load(open(OUT + 'posteriors.pkl', 'rb'))
lb = st.LumpBlock(); lb.names, lb.chain = P['lump']
xb = st.XBlock(lump=lb).fit(D, n=NIT); sm = st.summary(xb.chain, xb.names); sm['acc'] = xb.acc
sm.to_csv(OUT + 'post_X_end.csv', index=False); print(sm.round(4).to_string(index=False))
P['X_end'] = (xb.names, xb.chain); pickle.dump(P, open(OUT + 'posteriors.pkl', 'wb'))
rows = []
for b in D.batch:
    tr = D[D.batch != b].reset_index(drop=True); te = D[D.batch == b].reset_index(drop=True)
    if not np.isfinite(te.X_end.values[0]): continue
    l2 = st.LumpBlock().fit(tr[tr.pilot == 1].reset_index(drop=True), n=NIT, seed=3)
    te2 = te.copy(); te2['lump_pct'] = np.nan
    blk = st.XBlock(lump=l2).fit(tr, n=NIT, seed=4); Pp = blk.predict(te2)[:, 0]
    rows.append(dict(batch=b, idx=0, y=te.X_end.values[0], med=np.median(Pp), lo=np.percentile(Pp, 5), hi=np.percentile(Pp, 95)))
L = pd.DataFrame(rows); L.to_csv(OUT + 'lobo_X_end.csv', index=False)
xs = pc.spec('X_pct'); e = (L.med - L.y).abs(); cov = ((L.y >= L.lo) & (L.y <= L.hi)).mean(); acc = ((L.med >= xs) == (L.y >= xs)).mean()
print(L.round(2).to_string(index=False)); print(f'X LOBO MAE {e.mean():.2f}  cover90 {cov:.2f}  spec acc {acc:.2f}')
