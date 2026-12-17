"""Analysis 2 - pilot -> plant transfer.
Training: P1-P7 plus the first k = 0, 1, 2, 3 production batches in chronological order (B6, B7, B8).
Test: the remaining calibration production batches (B(6+k)-B12) and the external production batches B13-B18 (recipe rows as in
sequential_update.py: B12 protocol, logged seed-shot time and seed temperature, B13 shot time latent).
Models: grey-box model (D_z, PDI, lump+X blocks of stage_twin.py refitted, NIT iterations, seed 500+10k), prior-only grey-box model (targets masked, seed 77),
ridge on 12 raw inputs, ridge on mechanistic states, NN ensemble (bench_ml.fit_predict), same-scale mean (production training batches;
for k = 0 there is none, so the pilot mean is used - flagged).
90 % intervals: grey-box model = posterior-predictive 5-95 %; mean = training mean +/- t(0.95, m-1) s sqrt(1+1/m) over the same-scale training batches
(pooled training SD if fewer than 2 same-scale batches, flagged); ridge / NN = prediction +/- 1.645 x RMSE of the training-fold
leave-one-out residuals (transformed scale). Coverage and MAE are on the original scale, with D_z and PDI in specification units (x D_spec, x PDI_spec).
Outputs: out/v13_extra/a2_transfer_pred.csv, a2_transfer_summary.csv"""
import sys
from multiprocessing import Pool
from scipy.stats import t as tdist
from common import *

NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
D, _ = load_cal(); D = add_bench_features(D)
E = add_bench_features(external_rows(D))
PLANT = ['B6', 'B7', 'B8', 'B9', 'B10', 'B11', 'B12']
BN = {'ridge, 12 raw inputs': 'ridge regression (classical)', 'ridge, mechanistic states': 'ridge on mechanistic states, no priors',
      'NN ensemble': 'neural network, 2 hidden layers (DL)'}


def loo_rmse(bn, tr, prop):
    col, lg = PROPS[prop]; r = []
    for i in range(len(tr)):
        a = tr.drop(index=tr.index[i]); b = tr.iloc[[i]]
        p, _ = bench_predict(bn, a, b, prop)
        yy = b[col].values[0]
        r.append((np.log(p[0]) - np.log(yy)) if lg else (p[0] - yy))
    return float(np.sqrt(np.mean(np.square(r))))


def run(k):
    tr = pd.concat([D[D.pilot == 1], D[D.batch.isin(PLANT[:k])]], ignore_index=True)
    te = pd.concat([D[D.batch.isin(PLANT[k:])], E], ignore_index=True)
    fits = fit_twin(tr, NIT, seed=500 + 10 * k)
    pt = predict_twin(fits, te)
    rows = []
    for prop, (col, lg) in PROPS.items():
        y = te[col].values.astype(float)
        P = {'grey-box model (calibrated)': (pt[prop]['med'], pt[prop]['lo'], pt[prop]['hi'], False)}
        for m, bn in BN.items():
            p, fb = bench_predict(bn, tr, te, prop)
            s = loo_rmse(bn, tr, prop)
            lo, hi = (p * np.exp(-1.645 * s), p * np.exp(1.645 * s)) if lg else (p - 1.645 * s, p + 1.645 * s)
            P[m] = (p, lo, hi, fb)
        same = tr[tr.scale == 'prod'][col].dropna()
        if len(same) >= 1: mu_ = same.mean(); fbm = False
        else: mu_ = tr[col].mean(); fbm = True
        if len(same) >= 2: s, mm = same.std(ddof=1), len(same); fbs = False
        else: s, mm = tr[col].std(ddof=1), len(tr); fbs = True
        h = tdist.ppf(0.95, mm - 1) * s * np.sqrt(1 + 1 / mm)
        P['same-scale mean'] = (np.full(len(te), mu_), np.full(len(te), mu_ - h), np.full(len(te), mu_ + h), fbm or fbs)
        for m, (p, lo, hi, fb) in P.items():
            for j in range(len(te)):
                rows.append(dict(k=k, prop=prop, model=m, batch=te.batch[j], group='B6-B12 rest' if te.batch[j] in PLANT else 'B13-B18',
                                 y=y[j], pred=p[j], lo=lo[j], hi=hi[j], flag=bool(fb)))
    return rows


if __name__ == '__main__':
    with Pool(4) as pool: res = pool.map(run, [0, 1, 2, 3])
    P = pd.DataFrame([r for rr in res for r in rr])
    po_fit = fit_twin(D, NIT, seed=77, prior_only=True)
    extra = []
    for k in range(4):
        te = pd.concat([D[D.batch.isin(PLANT[k:])], E], ignore_index=True); po = predict_twin(po_fit, te)
        for prop, (col, _) in PROPS.items():
            for j in range(len(te)):
                extra.append(dict(k=k, prop=prop, model='prior-only grey-box model', batch=te.batch[j], group='B6-B12 rest' if te.batch[j] in PLANT else 'B13-B18',
                                  y=te[col][j], pred=po[prop]['med'][j], lo=po[prop]['lo'][j], hi=po[prop]['hi'][j], flag=False))
    P = to_spec_units(pd.concat([P, pd.DataFrame(extra)], ignore_index=True))      # D_z, PDI in x spec
    P['abs_err'] = (P.pred - P.y).abs(); P['in90'] = (P.y >= P.lo) & (P.y <= P.hi)
    P.to_csv(OUTX + 'a2_transfer_pred.csv', index=False)
    rows = []
    for (k, prop, m), g in P.groupby(['k', 'prop', 'model']):
        r = dict(k=k, prop=prop, model=m, flag=bool(g.flag.any()))
        for lab, gg in [('all', g), ('rest', g[g.group == 'B6-B12 rest']), ('ext', g[g.group == 'B13-B18'])]:
            r[f'MAE_{lab}'] = gg.abs_err.mean(); r[f'cover90_{lab}'] = gg.in90.mean(); r[f'n_{lab}'] = len(gg)
        rows.append(r)
    S = pd.DataFrame(rows)
    b = S[S.model == 'same-scale mean'].set_index(['k', 'prop']).MAE_all
    S['ratio_all_to_mean'] = S.MAE_all / S.set_index(['k', 'prop']).index.map(b).values
    S.to_csv(OUTX + 'a2_transfer_summary.csv', index=False)
    pd.set_option('display.width', 250); print(S.round(4).to_string(index=False))
