"""Benchmark of classical, machine-learning and deep-learning predictors against the stage-wise grey-box model.
Same leave-one-batch-out (LOBO) folds, same batches, same target transforms and same error metrics as the grey-box model
(out/validation_summary.csv).  Hyperparameters are fixed in advance or tuned only inside the training fold (nested).
Output: out/bench_ml.csv (per property x model), out/bench_ml_pred.csv (per batch), out/bench_ml_boot.csv."""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_twin as st, private_constants as pc
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import RidgeCV
from sklearn.cross_decomposition import PLSRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel as Ck
from sklearn.neural_network import MLPRegressor

OUT = st.HERE + '/out/'
D, _ = st.load(); D = D.set_index('batch')
D['pilot_f'] = D.pilot.astype(float)
D['t_sh'] = D.t_shot.fillna(pc.ref('t_shot_min'))      # latent seed-shot time of B6/B12 set to the protocol value
RAW = ['SP0', 'SPaq', 'DFaq', 'DF_shot', 't_sh', 'rpm_seed', 'seed_ext', 'KCl', 'feed_h', 'water_MO',
       'IA_late', 'pilot_f']   # St/BD/AA and the minor comonomers vary only at the rounding level of the recipe: excluded
D['l_rho'] = np.log(D.rho_s); D['l_S0'] = np.log(D.S0); D['l_th'] = np.log(D.theta); D['l_tsh'] = np.log(D.t_sh)
D['l_SPaq'] = np.log(D.SPaq); D['l_SPtot'] = np.log(D.SP0 + D.SPaq)
MECH = ['l_rho', 'l_S0', 'l_th', 'l_tsh', 'l_SPaq', 'l_SPtot', 'DFaq', 'seed_ext', 't_cook', 'pilot_f']


def models(n):
    return {
        'ridge regression (classical)': lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
        'PLS, 2 components (classical)': lambda: PLSRegression(n_components=min(2, n - 2)),
        'random forest (ML)': lambda: RandomForestRegressor(n_estimators=500, min_samples_leaf=2, random_state=0),
        'gradient boosting (ML)': lambda: GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0),
        'Gaussian process (ML)': lambda: GaussianProcessRegressor(Ck(1.0) * RBF(3.0, (0.3, 100)) + WhiteKernel(0.1, (1e-4, 10)),
                                                                  normalize_y=True, n_restarts_optimizer=3, random_state=0),
        'neural network, 2 hidden layers (DL)': 'mlp',
        'ridge on mechanistic states, no priors': lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
    }


def fit_predict(name, mk, Xtr, ytr, Xte):
    # recipe precision: inputs are rounded to 0.01 (plant units); a column is used only if it varies in the training fold
    Xtr, Xte = np.round(Xtr, 2), np.round(Xte, 2)
    v = np.array([len(np.unique(Xtr[:, k])) >= 2 and Xtr[:, k].std() > 1e-3 * max(abs(Xtr[:, k].mean()), 1e-9) for k in range(Xtr.shape[1])])
    Xtr, Xte = Xtr[:, v], Xte[:, v]
    sx = StandardScaler().fit(Xtr); Xtr, Xte = sx.transform(Xtr), sx.transform(Xte)
    mu, sd = ytr.mean(), ytr.std() + 1e-12; z = (ytr - mu) / sd
    if mk == 'mlp':   # ensemble of 5 seeds, weight decay; a small data set cannot support early stopping
        p = np.mean([MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, solver='lbfgs', max_iter=5000, random_state=s)
                     .fit(Xtr, z).predict(Xte) for s in range(5)], axis=0)
    else:
        m = mk()
        if isinstance(m, PLSRegression): m.n_components = min(m.n_components, Xtr.shape[1])
        m.fit(Xtr, z); p = np.ravel(m.predict(Xte))
    return p * sd + mu


# ---------------------------------------------------------------- targets (same batches / transforms as the grey-box model LOBO files)
def lobo(fn): return pd.read_csv(OUT + fn + '.csv')
PROPS = {}
# D_z, PDI and viscosity are back-transformed into specification units (x D_spec, x PDI_spec, x eta_spec): the PDI MAE and all
# per-batch values of out/bench_ml_pred.csv are then free of absolute plant values
ex_spec = lambda k: (lambda z: np.exp(z) / pc.spec_unit(k))
for key, fn, tf, metric in [('Dz', 'lobo_Dz_reactor', ex_spec('Dz'), 'MAPE'), ('PDI', 'lobo_PDI', ex_spec('PDI'), 'MAE'), ('X', 'lobo_X_end', None, 'MAE'),
                            ('Tg', 'lobo_Tg', None, 'MAE'), ('pH', 'lobo_pH_AC', None, 'MAE')]:
    L = lobo(fn); PROPS[key] = dict(L=L, tf=tf, metric=metric, groups=L.batch.values)
# viscosity: QC rows, features = solids and D_z of the row (the same information the Krieger-Dougherty block uses)
V = pd.read_csv(OUT + 'visc_set.csv'); V['idx'] = V.groupby('batch').cumcount(); LV = lobo('lobo_visc').merge(V, on=['batch', 'idx'])
assert np.allclose(LV.y, np.log(LV.visc)), 'visc row alignment'
PROPS['visc'] = dict(L=LV, tf=ex_spec('visc'), metric='MdAPE', groups=LV.batch.values)
LS = lobo('lobo_strip')
PROPS['strip'] = dict(L=LS, tf=None, metric='MAE', groups=LS.batch.values)


def metric(y, p, kind):
    if kind == 'MAPE': return np.mean(np.abs(p - y) / y) * 100
    if kind == 'MdAPE': return np.median(np.abs(p - y) / y) * 100
    return np.mean(np.abs(p - y))


def features(key, L):
    if key == 'visc': return {'raw': L[['solids', 'Dz']].values.astype(float), 'mech': L[['solids', 'Dz']].values.astype(float)}
    if key == 'strip':
        Q = pd.read_csv(st.HERE + '/data/Y_QC_stations.csv'); ac = Q[Q.station == 'AC'].groupby('batch').Dz.first()
        x = np.log(ac.reindex(L.batch).values / pc.size('Dz_strip_centre_nm')).reshape(-1, 1)
        return {'raw': x, 'mech': x}
    Dd = D.loc[L.batch]
    return {'raw': Dd[RAW].values.astype(float), 'mech': Dd[MECH].values.astype(float)}


rows, preds = [], []
for key, P in PROPS.items():
    L = P['L']; F = features(key, L); y = L.y.values.astype(float); g = P['groups']; tf = P['tf'] or (lambda z: z)
    if np.isnan(F['raw']).any():
        print(key, 'feature NaN rows:', np.isnan(F['raw']).any(axis=1).sum()); keep = ~np.isnan(F['raw']).any(axis=1)
    else: keep = np.ones(len(y), bool)
    out = {'stage-wise grey-box model': L.med.values.copy()}
    # same-scale mean (property-specific scale: pilot flag for batch properties; whole set for visc / strip)
    sc = D.reindex(L.batch).pilot.values if key not in ('visc', 'strip') else (np.where(L.solids.values > 45, 1, 0) if key == 'visc' else np.zeros(len(y)))
    out['same-scale mean (classical)'] = np.array([y[(g != b) & (sc == sc[i])].mean() for i, b in enumerate(g)])
    for name, mk in models(len(np.unique(g))).items():
        X = F['mech'] if 'mechanistic' in name else F['raw']
        p = np.full(len(y), np.nan)
        for b in np.unique(g):
            te = (g == b) & keep; tr = (g != b) & keep
            if te.sum() == 0: continue
            p[te] = fit_predict(name, mk, X[tr], y[tr], X[te])
        out[name] = p
    yy = tf(y)
    for name, p in out.items():
        ok = ~np.isnan(p)
        rows.append(dict(property=key, model=name, n=int(ok.sum()), metric=P['metric'], error=metric(yy[ok], tf(p[ok]), P['metric'])))
        for b, a, q in zip(g[ok], yy[ok], tf(p[ok])): preds.append(dict(property=key, model=name, batch=b, y=a, pred=q))
R = pd.DataFrame(rows)
base = R[R.model == 'same-scale mean (classical)'].set_index('property').error.copy()
# use exactly the baselines of out/validation_summary.csv (arithmetic same-scale / solids-class mean); stripping keeps the LOBO mean growth
VS = pd.read_csv(OUT + 'validation_summary.csv')
for k, pr, col in [('Dz', 'Dz_reactor (x D_spec)', 'MAPE_pct'), ('PDI', 'PDI (x PDI_spec)', 'MAE'), ('X', 'X_end (%)', 'MAE'), ('Tg', 'Tg (C)', 'MAE'),
                   ('pH', 'pH at discharge', 'MAE'), ('visc', 'viscosity', 'MAE')]:
    v = VS[(VS.property == pr) & VS.model.str.contains('mean')][col].values[0]; base[k] = v
    R.loc[(R.property == k) & (R.model == 'same-scale mean (classical)'), 'error'] = v
R['ratio_to_mean'] = R.apply(lambda r: r.error / base[r.property], axis=1)
R.to_csv(OUT + 'bench_ml.csv', index=False); Pd = pd.DataFrame(preds); Pd.to_csv(OUT + 'bench_ml_pred.csv', index=False)

# paired bootstrap over batches: grey-box model error minus best other model error (per property)
rng = np.random.default_rng(1); B = []
for key in PROPS:
    r = R[(R.property == key) & (R.model != 'stage-wise grey-box model') & (R.model != 'same-scale mean (classical)')]
    best = r.sort_values('error').iloc[0].model
    a = Pd[(Pd.property == key) & (Pd.model == 'stage-wise grey-box model')].reset_index(drop=True)
    c = Pd[(Pd.property == key) & (Pd.model == best)].reset_index(drop=True)
    kind = PROPS[key]['metric']; bat = a.batch.values; ub = np.unique(bat); d = []
    for _ in range(4000):
        s = rng.choice(ub, len(ub)); idx = np.concatenate([np.where(bat == u)[0] for u in s])
        d.append(metric(a.y.values[idx], a.pred.values[idx], kind) - metric(c.y.values[idx], c.pred.values[idx], kind))
    B.append(dict(property=key, best_other=best, diff=metric(a.y, a.pred, kind) - metric(c.y, c.pred, kind),
                  lo=np.percentile(d, 2.5), hi=np.percentile(d, 97.5)))
pd.DataFrame(B).to_csv(OUT + 'bench_ml_boot.csv', index=False)
pd.set_option('display.width', 200)
print(R.pivot(index='model', columns='property', values='error').round(3).to_string())
print(R.pivot(index='model', columns='property', values='ratio_to_mean').round(2).to_string())
print(pd.DataFrame(B).round(3).to_string())
