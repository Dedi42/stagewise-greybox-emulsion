"""E12b (round 2): MISSPECIFIED truth: the pilot radical-flux slope is steeper than the production one by 0.6 (scale-specific slope),
which the fitted common-slope model cannot represent. Otherwise as E12.
E12 (additional analysis): known-truth test of the evidence labels and interval coverage, PDI submodel M2.
Truth = frozen posterior median of M2 at the 14 actual recipes, with the blend-time and external-seed terms (class iv, sign unresolved)
set to zero (true null effects). y_sim = mu(truth) + N(0, sigma_truth). Each data set is refitted (i) as in the paper (sign constraints,
literature priors) for 90% interval coverage, and (ii) without sign constraints and with doubled prior widths, the label scenario:
an effect is 'sign confirmed' when its theoretical sign keeps posterior probability >= 0.9.
Reported: per coefficient, share of data sets in which the sign is confirmed (power for true effects, false-label rate for null effects)
and 90% coverage. Frozen posteriors only read. Output: analyses/out/e12b_known_truth_misspec.csv"""
import numpy as np, pandas as pd, sys, hashlib, time
from common_analyses import *                   # paths, pc, st, fw, normalized recipe grid, limits
check_frozen()                                  # frozen posteriors.pkl (withheld) must match the hash quoted in the article
D, _ = st.load(); B = fw.load_blocks(D=D); blk0 = B['PDI']
D = D[np.isfinite(D.PDI_end.values)].reset_index(drop=True)
truth = np.median(blk0.chain, 0); names = blk0.names
truth[names.index('b_mix')] = 0.0; truth[names.index('b_seed')] = 0.0
blk = st.PDIBlock(D, True); blk.miss_ref = D.batch.values
mu = blk.mu(truth, D) - 0.6 * D.pilot.values * np.log(D.rho_s.values / pc.ref('SP0_phm')); sig = truth[-1]
def _pub(k, v):                                 # coefficient in the normalized units of the posterior CSV files
    nm, sh, f = pc.param_public('PDI', k); return (v + sh) * f
theory_sign = dict(b_rho=-1, b_t=1, b_mix=1, b_aq=1, b_df=1, b_seed=-1)
N = int(sys.argv[1]) if len(sys.argv) > 1 else 40; NIT = int(sys.argv[2]) if len(sys.argv) > 2 else 20000
rng = np.random.default_rng(112); rows = []; t0 = time.time()
for n in range(N):
    y = mu + rng.normal(0, sig, len(D)); Dn = D.copy(); Dn['PDI_end'] = np.exp(y)
    st.SIGN, st.SD_SCALE = True, 1.0; b1 = st.PDIBlock(Dn, True).fit(Dn, n=NIT, seed=n)
    st.SIGN, st.SD_SCALE = False, 2.0; b2 = st.PDIBlock(Dn, True).fit(Dn, n=NIT, seed=1000 + n)
    st.SIGN, st.SD_SCALE = True, 1.0
    for k, sgn in theory_sign.items():
        j = names.index(k); c1 = b1.chain[:, j]; c2 = b2.chain[:, j]
        lo, hi = np.percentile(c1, [5, 95])
        rows.append(dict(sim=n, coef=k, truth=_pub(k, truth[j]), cover90=lo <= truth[j] <= hi,
                         P_theory_sign=np.mean(np.sign(c2) == sgn), confirmed=np.mean(np.sign(c2) == sgn) >= 0.9,
                         contraction=1 - c2.std() / (blk0.chain[:, j].std() if False else 1) ))
    print(n, round(time.time() - t0), flush=True)
R = pd.DataFrame(rows)
S = R.groupby('coef').agg(truth=('truth', 'first'), share_sign_confirmed=('confirmed', 'mean'), cover90=('cover90', 'mean'), mean_P_theory_sign=('P_theory_sign', 'mean')).reset_index()
S['n_sim'] = N; print(S.round(3).to_string()); S.to_csv(RES / 'e12b_known_truth_misspec.csv', index=False); R.to_csv(RES / 'e12b_runs.csv', index=False)
