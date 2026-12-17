"""Draw 14 SYNTHETIC batches (7 pilot, 7 production) for the demo. No plant data are used.

1. One 'true' parameter set is drawn from the literature priors of the D_z, PDI, lump and conversion blocks of stage_twin.py
   (Table S2 / stage_twin/PRIORS_and_SOURCES.md), with the same sign constraints; the D_z intercept, which has no prior in the
   model, is set so that the reference recipe sits at 0.9 D_spec, and the residual SDs are drawn from their half-normal priors
   (capped, so that the illustration stays readable).
2. Lever settings are drawn at random inside the normalized plant ranges of the article (x ref, fraction of range, dT in K).
   Two production batches get no logged seed-shot time (latent in the fit, as B6 and B12 in the article).
3. Properties are forward-simulated with the blocks of stage_twin.py plus Gaussian noise of the drawn residual SDs.
Outputs: synthetic_batches.csv (normalized: levers; D_z and PDI as ratio to the specification; X in %; lumps as ratio to the
coagulum limit) and synthetic_true_parameters.csv (the drawn parameters, in the normalized parameter units of the article: d0_rel_spec, ...). Seed 2026."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # also runs under python -I
import numpy as np, pandas as pd
from demo_common import *

rng = np.random.default_rng(2026)
N_PILOT = N_PROD = 7


def pos(m, s, lo=0.0, hi=np.inf):
    """normal prior truncated to [lo, hi] (the sign constraints of the model)"""
    while True:
        x = rng.normal(m, s)
        if lo <= x <= hi: return x


# ---------------------------------------------------------------- 1. parameters from the priors (demo units)
th = {}
th['Dz'] = dict(d0=np.nan, d_pilot=rng.normal(0, 0.2), a_SE=rng.normal(0.4, 0.1), k_KCl=rng.normal(0, 0.315),
                ln_ds=rng.normal(np.log(40), 0.3), sigma=min(abs(rng.normal(0, 0.1)), 0.08))
th['PDI'] = dict(p0=np.log(0.8) + rng.normal(0, 0.3), p_pilot=rng.normal(0, 1.0) * 0.5, b_rho=-pos(1.2, 0.4), b_t=pos(1.0, 0.5),
                 b_mix=pos(0.5, 0.5), b_aq=pos(0.5, 0.5), b_df=pos(0.35, 0.35), b_seed=-pos(0.1, 0.2), sigma=min(abs(rng.normal(0, 0.5)), 0.25))
th['lump'] = dict(l0=rng.normal(0, 2) * 0.5, l_rho=pos(2, 2), l_aq=rng.normal(0, 2) * 0.5, l_df=pos(1.4, 1.4), l_feed=rng.normal(0, 6),
                  sigma=min(abs(rng.normal(0, 1.0)), 0.5))
th['X'] = dict(ln_u0=rng.normal(np.log(2), 1.0) * 0.5 + 0.5 * np.log(2), k_c=pos(6, 6) / pc.t_end_min(), alpha=rng.uniform(0, 1), b_I=pos(0.5, 0.25),
               sigma=min(abs(rng.normal(0, 2.0)), 1.0))
# the prior SDs of p0, p_pilot, l0, l_aq and ln_u0 are wide; their draws are shrunk by 0.5 (and p0 by 0.3) so that the synthetic
# batches stay in a plausible range around the specification - the fit itself uses the full priors of stage_twin.py

# ---------------------------------------------------------------- 2. lever settings (normalized plant ranges of the article)
def levers(n, scale):
    L = pd.DataFrame({
        'SP0_rel': rng.uniform(2 / 3, 4 / 3, n), 'SPaq_rel': rng.uniform(0.4, 1.4, n), 'DFaq_rel': rng.uniform(1.0, 2.0, n),
        'DF_shot_frac': rng.choice([0.0, 1.0], n), 't_shot_rel': rng.uniform(4 / 7, 19 / 14, n),
        'N_seed_rel': rng.uniform(5 / 7, 1.0, n) if scale == 'prod' else np.full(n, 6 / 7),
        'dT_seed_mean20_K': rng.uniform(-4.5, 0.5, n), 'seed_ext_frac': rng.choice([0.0, 0.0, 1.0], n),
        'KCl_frac': rng.choice([0.0, 0.5, 1.0], n), 'feed_rel': rng.choice([1.0, 7 / 6], n), 'S0_rel': rng.uniform(0.95, 1.05, n)})
    L.insert(0, 'scale', scale)
    return L

S = pd.concat([levers(N_PILOT, 'pilot'), levers(N_PROD, 'prod')], ignore_index=True)
S.insert(0, 'batch', [f'SP{i + 1}' for i in range(N_PILOT)] + [f'SB{i + 1}' for i in range(N_PROD)])
t_true = S.t_shot_rel.values.copy()
miss = [N_PILOT + 1, N_PILOT + 4]                                # two production batches without a logged seed shot

# ---------------------------------------------------------------- 3. forward simulation with the model blocks
D = model_frame(S)
D['t_shot'] = t_true
dz = st.DzBlock(); v = th['Dz']
ref = D.iloc[[N_PILOT]].copy()                                  # d0: reference recipe at 0.9 D_spec
for k, val in dict(SP0=1.0, SPaq=1.0, DFaq=1.0, DF_shot=0.0, KCl=0.0, seed_ext=0.0, kd_seed=1.0, rho_s=1.0, S0=1.0, pilot=0).items(): ref[k] = val
t0 = [0.0, v['d_pilot'], v['a_SE'], v['k_KCl'], v['ln_ds'], v['sigma']]
v['d0'] = np.log(0.9 * pc.spec('Dz_nm')) - dz.mu(np.array(t0), ref)[0]
tD = np.array([v[k] for k in dz.names])
lnDz = dz.mu(tD, D) + rng.normal(0, v['sigma'], len(D))

D0 = D.copy(); D0['t_shot'] = t_true
pb = st.PDIBlock(D0.assign(t_shot=t_true)); v = th['PDI']
tP = np.array([v[k] for k in ['p0', 'p_pilot', 'b_rho', 'b_t', 'b_mix', 'b_aq', 'b_df', 'b_seed']] + [v['sigma']])
lnPDI = pb._lin(tP, D0, t_true, v['p_pilot']) + rng.normal(0, v['sigma'], len(D))

lb = st.LumpBlock(); v = th['lump']; tL = np.array([v[k] for k in lb.names])
lnL = lb.mu(tL, D) + rng.normal(0, v['sigma'], len(D))
lump = np.where(D.pilot == 1, np.exp(lnL), np.nan)

xb = st.XBlock(); v = th['X']; tX = np.array([v[k] for k in xb.names])
DX = D.copy(); DX['lump_pct'] = lump; xb._L = xb.lump_of(DX)
X = np.minimum(xb.mu(tX, DX) + rng.normal(0, v['sigma'], len(D)), 100.0)

S['t_shot_rel'] = np.where(np.isin(np.arange(len(S)), miss), np.nan, t_true)
S['Dz_rel_spec'] = np.exp(lnDz) / pc.spec('Dz_nm')
S['PDI_rel_spec'] = np.exp(lnPDI) / pc.spec('PDI')
S['X_end_pct'] = X
S['lump_rel_spec'] = lump / pc.spec('coagulum_pct')
S['true_t_shot_rel_if_latent'] = np.where(np.isin(np.arange(len(S)), miss), t_true, np.nan)
S.round(5).to_csv(CSV, index=False)
TP = pd.DataFrame([dict(block=b, param=k, true_value=val) for b, d in th.items() for k, val in d.items()])
pc.params_public(TP, loc_cols=('true_value',)).round(5).to_csv(               # same parameter units as the article (d0_rel_spec, ...)
    os.path.join(HERE, 'synthetic_true_parameters.csv'), index=False)
pd.set_option('display.width', 220)
print(S.round(3).to_string(index=False))
print('true parameters:', {b: {k: round(x, 3) for k, x in d.items()} for b, d in th.items()})
