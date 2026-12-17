"""v13 referee analyses - shared helpers.
Reuses the frozen model code unchanged: stage_twin.py (blocks, priors, likelihoods, adaptive Metropolis sampler), forward.py
(posterior-predictive simulation) and the baseline learners of bench_ml.py (ridge / NN via bench_ml.fit_predict).
bench_ml.py writes its outputs at import time, so only its definitions section (everything above the '# ---- targets' marker:
feature lists RAW / MECH, models(), fit_predict()) is executed here; nothing in out/ is written.
No file in out/ (frozen forecasts, posteriors) is modified by any v13_extra script; new outputs go to out/v13_extra/."""
import os, sys
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
import stage_twin as st, forward as fw, private_constants as pc

OUT0 = ROOT + '/out/'
OUTX = ROOT + '/out/v13_extra/'
os.makedirs(OUTX, exist_ok=True)

# ------------------------------------------------------------------ baseline learners: definitions section of bench_ml.py, verbatim
_src = open(ROOT + '/bench_ml.py', encoding='utf-8').read()
_cut = _src.index('# ---------------------------------------------------------------- targets')
BENCH = {'__file__': ROOT + '/bench_ml.py', '__name__': 'bench_ml_defs'}
exec(compile(_src[:_cut], 'bench_ml.py[definitions]', 'exec'), BENCH)
RAW, MECH, fit_predict, bench_models = BENCH['RAW'], BENCH['MECH'], BENCH['fit_predict'], BENCH['models']


def add_bench_features(D):
    """the feature columns of bench_ml.py (same definitions, applied to an arbitrary recipe frame)"""
    D = D.copy()
    D['pilot_f'] = D.pilot.astype(float)
    D['t_sh'] = D.t_shot.fillna(pc.ref('t_shot_min'))
    D['l_rho'] = np.log(D.rho_s); D['l_S0'] = np.log(D.S0); D['l_th'] = np.log(D.theta); D['l_tsh'] = np.log(D.t_sh)
    D['l_SPaq'] = np.log(D.SPaq); D['l_SPtot'] = np.log(D.SP0 + D.SPaq)
    return D


def load_cal():
    D, Q = st.load()
    D.loc[D.batch == 'B8', 'Tg'] = -1.67          # as run_fit.py
    return D, Q


def external_rows(D):
    """B13-B18 as in sequential_update.py (B12 protocol; logged seed-shot time and seed temperature; B13 latent).
    The `lot` column of external_B13_B18.csv is never carried over. Logged seed temperatures (private file) are converted to dT."""
    E = pd.read_csv(OUT0 + 'external_B13_B18.csv')
    ref = D[D.batch == 'B12'].iloc[0]
    new = []
    for r in E.itertuples():
        x = ref.copy(); x['batch'] = r.B; x['t_shot'] = r.t_shot_logged if np.isfinite(r.t_shot_logged) else np.nan
        x['kd_seed'] = st.kd_ratio(r.T_mean20_logged - pc.T_ref_C()) if np.isfinite(r.T_mean20_logged) else 1.0
        x['rpm_seed'] = pc.ref('rpm_seed'); x['Dz_end'] = r.Dz; x['PDI_end'] = r.PDI; x['X_end'] = r.X
        x['lump_pct'] = np.nan; x['Tg'] = np.nan
        new.append(x)
    X = pd.DataFrame(new).reset_index(drop=True)
    X['rho_s'] = X.SP0 * X.kd_seed; X['theta'] = [st.theta_mix(s, rr) for s, rr in zip(X.scale, X.rpm_seed)]
    return X


PROPS = {'Dz': ('Dz_end', True), 'PDI': ('PDI_end', True), 'X': ('X_end', False)}   # column, log-transformed target


def to_spec_units(P, cols=('y', 'pred', 'lo', 'hi')):
    """D_z and PDI rows of a prediction table in specification units (x D_spec, x PDI_spec), so that MAE, intervals and errors of
    the written tables carry no absolute plant value; conversion (%) is unchanged"""
    P = P.copy(); u = P['prop'].map(pc.spec_unit).astype(float)
    for c in cols:
        if c in P: P[c] = P[c] / u
    return P


def fit_twin(tr, nit, seed, prior_only=False):
    """D_z, PDI, lump (pilot rows) and conversion blocks of stage_twin.py fitted on the training rows.
    prior_only=True: the same blocks with every target masked (likelihood = 0), i.e. MCMC samples of the prior."""
    tr = tr.reset_index(drop=True).copy()
    if prior_only:
        for c in ['Dz_end', 'PDI_end', 'X_end', 'lump_pct']: tr[c] = np.nan
    fits = {}
    fits['Dz'] = st.DzBlock().fit(tr, n=nit, seed=seed + 1)
    fits['PDI'] = st.PDIBlock(tr, free_scale=True).fit(tr, n=nit, seed=seed + 2)
    trp = tr[tr.pilot == 1].reset_index(drop=True)
    if len(trp) == 0: trp = tr.iloc[:1].copy(); trp['lump_pct'] = np.nan     # no pilot batch in the fold: lump block = prior
    lb = st.LumpBlock().fit(trp, n=nit, seed=seed + 3)
    fits['X'] = st.XBlock(lump=lb).fit(tr, n=nit, seed=seed + 4)
    return fits


def predict_twin(fits, te, rng_seed=1):
    """posterior-predictive median and 5/95 % limits (original scale) for the held-out rows; held-out lumps are predicted (run_fit.py)."""
    te = te.reset_index(drop=True).copy(); te['lump_pct'] = np.nan
    out = {}
    for k, (col, lg) in PROPS.items():
        S = fits[k].predict(te, rng=np.random.default_rng(rng_seed))
        if lg: S = np.exp(S)
        out[k] = dict(samples=S, med=np.median(S, 0), lo=np.percentile(S, 5, 0), hi=np.percentile(S, 95, 0))
    return out


def bench_predict(name, tr, te, prop):
    """bench_ml.fit_predict on the transformed target; returns predictions on the original scale (fallback: training mean)."""
    col, lg = PROPS[prop]
    feats = MECH if 'mechanistic' in name else RAW
    ytr = tr[col].values.astype(float); ytr = np.log(ytr) if lg else ytr
    mk = bench_models(len(tr))[name]
    try:
        p = fit_predict(name, mk, tr[feats].values.astype(float), ytr, te[feats].values.astype(float)); fb = False
    except Exception:
        p = np.full(len(te), ytr.mean()); fb = True
    return (np.exp(p) if lg else p), fb


def same_scale_mean(tr, te, prop):
    """arithmetic mean of the training batches of the same scale (validation_summary.csv convention); if the training fold has no
    batch of that scale, the mean of all training batches (flagged)."""
    col, _ = PROPS[prop]; out, fb = [], []
    for s in te.scale:
        o = tr[tr.scale == s][col].dropna()
        if len(o): out.append(o.mean()); fb.append(False)
        else: out.append(tr[col].dropna().mean()); fb.append(True)
    return np.array(out), np.array(fb)
