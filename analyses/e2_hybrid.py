"""E2 (additional analysis): physics + data collaboration, same LOBO folds as stage_twin/bench_ml.py.
 (a) equal-weight average of the stage-wise grey-box model and ridge (weights fixed in advance, no tuning: no leakage)
 (b) residual learning: ridge on mechanistic states fitted to the stage-wise model's out-of-fold residuals of the
     training batches (stacked generalization; small leak noted: those residuals come from folds that saw the test batch)
Errors in the units of Table 3 of the article (D_z MAPE %, PDI MAE in x PDI_spec, X MAE in % points); bench_ml.py writes its
per-batch predictions in specification units. Output: analyses/out/e2_hybrid.csv"""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from common_analyses import OUT, RES, st, pc
MODEL = 'stage-wise grey-box model'                     # model label of bench_ml.py
P = pd.read_csv(OUT / 'bench_ml_pred.csv'); B = pd.read_csv(OUT / 'bench_ml.csv')
D, _ = st.load(); D = D.set_index('batch'); D['pilot_f'] = D.pilot.astype(float); D['t_sh'] = D.t_shot.fillna(pc.ref('t_shot_min'))
D['l_rho'] = np.log(D.rho_s); D['l_S0'] = np.log(D.S0); D['l_th'] = np.log(D.theta); D['l_tsh'] = np.log(D.t_sh)
D['l_SPaq'] = np.log(D.SPaq); D['l_SPtot'] = np.log(D.SP0 + D.SPaq)
MECH = ['l_rho', 'l_S0', 'l_th', 'l_tsh', 'l_SPaq', 'l_SPtot', 'DFaq', 'seed_ext', 't_cook', 'pilot_f']
def met(y, p, k): return 100 * np.mean(abs(p - y) / y) if k == 'Dz' else np.mean(abs(p - y))
tfw = {'Dz': (np.log, np.exp), 'PDI': (np.log, np.exp), 'X': (lambda z: z, lambda z: z)}
rows = []
for k in ['Dz', 'PDI', 'X']:
    g = lambda m: P[(P.property == k) & (P.model == m)].set_index('batch')
    tw, rd, mean = g(MODEL), g('ridge regression (classical)'), g('same-scale mean (classical)')
    b = tw.index.values; y = tw.y.values; f, fi = tfw[k]
    base = B[(B.property == k) & (B.model == 'same-scale mean (classical)')].error.values[0]
    ens = fi(0.5 * f(tw.pred.values) + 0.5 * f(rd.loc[b].pred.values))
    res = f(y) - f(tw.pred.values); X = D.loc[b, MECH].values.astype(float); hyb = np.empty(len(b))
    for i in range(len(b)):
        tr = np.arange(len(b)) != i; Xt = X[tr]; v = Xt.std(0) > 1e-9
        sx = StandardScaler().fit(Xt[:, v]); m = RidgeCV(alphas=np.logspace(-1, 4, 30)).fit(sx.transform(Xt[:, v]), res[tr])
        hyb[i] = fi(f(tw.pred.values[i]) + m.predict(sx.transform(X[i:i + 1, v]))[0])
    best = B[(B.property == k) & ~B.model.isin([MODEL, 'same-scale mean (classical)'])].sort_values('error').iloc[0]
    prod = np.array([x.startswith('B') for x in b])
    for name, p in [('stage-wise model (Table 3)', tw.pred.values), ('ridge (Table 3)', rd.loc[b].pred.values),
                    (f'best ML/statistical: {best.model}', g(best.model).loc[b].pred.values),
                    ('(a) average: stage-wise + ridge', ens), ('(b) stage-wise + ridge residual correction', hyb)]:
        e = met(y, p, k)
        rows.append(dict(property=k, predictor=name, error=e, ratio_to_mean=e / base,
                         error_production=met(y[prod], p[prod], k), n=len(b)))
R = pd.DataFrame(rows); pd.set_option('display.width', 220); print(R.round(3).to_string())
R.to_csv(RES / 'e2_hybrid.csv', index=False)
