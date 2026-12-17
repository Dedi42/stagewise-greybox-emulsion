"""Stage 1 validation metrics in the format of the project report (MAPE, RMSE, R2, max error, pass < 5%) at the end of the batch;
D_z and PDI in specification units.
(a) the 12 production batches B6-B17, as in the earlier PBE-model report: B6-B12 held-out (nested LOBO) predictions; B13-B17 predicted
    from the B12 protocol (their seed-shot time was not recorded), median of the predictive band;
(b) all 14 calibration batches (P1-P7 at pilot scale, B6-B12 at production scale), held-out.
Output: out/stage1_metrics.csv, out/stage1_per_batch_12.csv"""
import os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import private_constants as pc
OUT = os.path.dirname(os.path.abspath(__file__)) + '/out/'
# D_z and PDI in specification units (x D_spec, x PDI_spec): RMSE and max error carry no absolute plant value; external_band.csv and
# external_B13_B17.csv are already written in these units by evaluate.py
P = {'PS (D_z, x D_spec)': ('lobo_Dz_reactor', np.exp, 'Dz_reactor', 'Dz'), 'PDI (x PDI_spec)': ('lobo_PDI', np.exp, 'PDI', 'PDI'),
     'Conversion (%)': ('lobo_X_end', None, 'X_end', 'X')}
EB = pd.read_csv(OUT + 'external_band.csv'); EX = pd.read_csv(OUT + 'external_B13_B17.csv')


def metrics(y, p):
    e = np.abs(p - y) / y * 100
    return dict(n=len(y), MAPE=e.mean(), RMSE=np.sqrt(np.mean((p - y) ** 2)), R2=1 - np.sum((p - y) ** 2) / np.sum((y - y.mean()) ** 2),
                max_err_pct=e.max(), pass5=int((e < 5).sum()))


rows, per = [], []
for nm, (fn, tf, ek, xk) in P.items():
    L = pd.read_csv(OUT + fn + '.csv'); u = pc.spec_unit(xk); t = (lambda v, f=tf: f(v) / u) if tf else (lambda v: v)
    L['y'], L['p'] = t(L.y), t(L.med)
    b20 = L[L.batch.str.match(r'B(6|7|8|9|10|11|12)$')][['batch', 'y', 'p']]
    ext = pd.DataFrame({'batch': EX.B, 'y': EX[xk], 'p': np.median(EB[ek])})
    A = pd.concat([b20, ext], ignore_index=True)
    rows.append(dict(set='12 production batches B6-B17', property=nm, **metrics(A.y.values, A.p.values)))
    rows.append(dict(set='14 calibration batches (held-out)', property=nm, **metrics(L.y.values, L.p.values)))
    per.append(A.assign(property=nm, err_pct=100 * (A.p - A.y) / A.y))
R = pd.DataFrame(rows); R.to_csv(OUT + 'stage1_metrics.csv', index=False); print(R.round(3).to_string())
pd.concat(per).to_csv(OUT + 'stage1_per_batch_12.csv', index=False)
