"""Prior-only D_z block: the intercept d0 of DzBlock has NO prior in stage_twin.py (flat, improper), so with the targets masked the
sampler random-walks in d0 and the prior-predictive D_z is undefined (a1/a2/a3 raw prior-only D_z rows are meaningless: median ~0).
For a usable prior-only reference, d0 is pinned at the code's own starting value / reference diameter, ln D_ref (DzBlock.x0 and the
reference diameter of the seed-count ratio; private constant). This is the only change; all other D_z parameters are sampled from their priors.
Because nothing is learned from data, pinning d0 in the prior samples is identical to a point-mass prior on d0.
Writes out/v13_extra/a0_prior_only_dz_pinned_pred.csv (calibration + external batches) and the pinned chain for a3d."""
import pickle
from common import *

NIT = 20000
D, _ = load_cal(); E = external_rows(D)
Dm = D.copy()
for c in ['Dz_end', 'PDI_end', 'X_end', 'lump_pct']: Dm[c] = np.nan
b = st.DzBlock().fit(Dm, n=NIT, seed=78)
print('raw prior-only d0 draws: 5/50/95 %', np.percentile(b.chain[:, 0], [5, 50, 95]).round(1))
b.chain[:, 0] = np.log(pc.size('Dz_ref_nm'))
pickle.dump((b.names, b.chain), open(OUTX + 'a0_prior_only_dz_pinned_chain.pkl', 'wb'))
A = pd.concat([D, E], ignore_index=True)
S = np.exp(b.predict(A, rng=np.random.default_rng(1)))
U = pc.spec('Dz_nm')                                   # written in specification units (x D_spec), as a1/a2
R = pd.DataFrame(dict(batch=A.batch, y=A.Dz_end / U, pred=np.median(S, 0) / U, lo=np.percentile(S, 5, 0) / U, hi=np.percentile(S, 95, 0) / U))
R.to_csv(OUTX + 'a0_prior_only_dz_pinned_pred.csv', index=False); print(R.round(2).to_string(index=False))
