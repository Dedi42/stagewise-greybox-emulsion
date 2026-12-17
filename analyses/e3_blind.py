"""E3 (additional analysis): strict blind test on B13-B18 (never used in calibration), everything fitted on B6-B12 / PL1-PL7 only.
 - mid-batch D_z update (conserved particle number from 0.6 of the batch time; offset c fitted on B6-B12 only)
 - (a) equal-weight average of the frozen stage-wise prediction and ridge trained on the 14 calibration batches
Baseline: production mean of B6-B12. D_z as MAPE (%), PDI MAE in x PDI_spec, X MAE in % points. Output: analyses/out/e3_blind.csv"""
import warnings, numpy as np, pandas as pd
warnings.filterwarnings('ignore')
from sklearn.linear_model import RidgeCV
from sklearn.preprocessing import StandardScaler
from common_analyses import RES, st, pc, external_frame, inprocess_pivot, wp_per_conv
E = external_frame().set_index('B'); NB = list(E.index)
V, P = inprocess_pivot()
K6, K3 = wp_per_conv(1.0), wp_per_conv(0.6)            # wp/(X/100) at the end and at 0.6 of the batch time (private)
cal = ['B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12']
def raw(b, x6): return np.log(P.loc[b, ('Dz', 0.6)]) + np.log(K6 * x6 / (K3 * P.loc[b, ('conv', 0.6)])) / 3
x6c = P.loc[cal, ('conv', 1.0)].mean()
c = np.mean([np.log(P.loc[b, ('Dz', 1.0)]) - raw(b, P.loc[b, ('conv', 1.0)]) for b in cal])
rows = []
def add(prop, name, y, p, kind):
    e = 100 * np.mean(abs(p / y - 1)) if kind == 'MAPE' else np.mean(abs(p - y)) / pc.spec_unit(prop)   # PDI in x PDI_spec
    rows.append(dict(property=prop, predictor=name, metric=kind if prop != 'PDI' else 'MAE (x PDI_spec)', error=e, n=len(y)))
D, _ = st.load(); D = D.set_index('batch')
ymean = {'Dz': np.exp(np.log(D.loc[cal, 'Dz_end']).mean()), 'PDI': D.loc[cal, 'PDI_end'].mean(), 'X': D.loc[cal, 'X_end'].mean()}
yD = E.Dz.values
add('Dz', 'production mean B6-B12', yD, np.full(6, ymean['Dz']), 'MAPE')
add('Dz', 'frozen stage-wise model (recipe only)', yD, E.Dz_med.values, 'MAPE')
add('Dz', 'mid-batch update at 0.6 of batch time', yD, np.array([np.exp(raw(b, x6c) + c) for b in NB]), 'MAPE')
# ridge on the 14 calibration batches (bench_ml.py raw features), applied to the B12 recipe with each batch's logged shot time
TREF = pc.ref('t_shot_min')
D['pilot_f'] = D.pilot.astype(float); D['t_sh'] = D.t_shot.fillna(TREF)
RAW = ['SP0', 'SPaq', 'DFaq', 'DF_shot', 't_sh', 'rpm_seed', 'seed_ext', 'KCl', 'feed_h', 'water_MO', 'IA_late', 'pilot_f']
Xtr = np.round(D[RAW].values.astype(float), 2); v = Xtr.std(0) > 1e-6; sx = StandardScaler().fit(Xtr[:, v])
Xn = np.repeat(D.loc[['B12'], RAW].values.astype(float), 6, 0); Xn[:, RAW.index('t_sh')] = E.t_shot_logged.fillna(TREF).values
for prop, col, f, fi, kind in [('PDI', 'PDI_end', np.log, np.exp, 'MAE'), ('X', 'X_end', lambda z: z, lambda z: z, 'MAE')]:
    yt = f(D[col].values.astype(float)); m = RidgeCV(alphas=np.logspace(-3, 3, 25)).fit(sx.transform(Xtr[:, v]), (yt - yt.mean()) / yt.std())
    rp = fi(m.predict(sx.transform(np.round(Xn, 2)[:, v])) * yt.std() + yt.mean())
    tw = E[prop + '_med'].values; y = E[prop].values
    add(prop, 'production mean B6-B12', y, np.full(6, ymean[prop]), kind)
    add(prop, 'frozen stage-wise model', y, tw, kind); add(prop, 'ridge (14 batches)', y, rp, kind)
    add(prop, '(a) average: stage-wise + ridge', y, fi(0.5 * f(tw) + 0.5 * f(rp)), kind)
R = pd.DataFrame(rows); print(R.round(3).to_string()); R.to_csv(RES / 'e3_blind.csv', index=False)
