"""Analysis 1 - learning curve for D_z, PDI and X on the 14 calibration batches (P1-P7, B6-B12).
For n_train = 2, 4, 6, 8, 10, 12: 20 distinct random training subsets (rng seed 2026); n_train = 13: all 14 leave-one-batch-out folds.
The remaining calibration batches are predicted. Models:
  grey-box model (full calibrated): D_z, PDI, lump+X blocks of stage_twin.py refitted on the subset (adaptive Metropolis, NIT iterations,
                                   30 % burn-in, thin 10; fold seed = 1000*n_train + 10*rep); point prediction = posterior-predictive median
  prior-only grey-box model       : the same blocks with all targets masked (prior samples), fitted once (seed 77)
  ridge (12 raw inputs)    : bench_ml.fit_predict, RidgeCV, RAW features
  ridge (mechanistic)      : bench_ml.fit_predict, RidgeCV, MECH features
  NN                       : bench_ml.fit_predict, 5-seed MLP(32,16) ensemble
  same-scale mean          : arithmetic mean of the training batches of the same scale (all training batches if none of that scale)
Metric: MAE in specification units (D_z x D_spec, PDI x PDI_spec; X in %) over the held-out batches of each subset, and its ratio to the same-scale-mean MAE.
Assumptions: batches exchangeable within the calibration set (random subsets ignore the chronological order); log-normal errors for D_z and PDI,
normal for X (as in the frozen model); held-out pilot lumps predicted from the lump block (as run_fit.py).
Outputs: out/v13_extra/a1_learning_curve_folds.csv, a1_learning_curve_summary.csv, a1_learning_curve_pred.csv, fig_a1_learning_curve.png/.tif"""
import sys, time, itertools
from multiprocessing import Pool
from common import *

NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
NS = [2, 4, 6, 8, 10, 12, 13]; NREP = 20; SEED = 2026
MODELS = ['grey-box model (calibrated)', 'prior-only grey-box model', 'ridge, 12 raw inputs', 'ridge, mechanistic states', 'NN ensemble', 'same-scale mean']
BENCH_NAME = {'ridge, 12 raw inputs': 'ridge regression (classical)', 'ridge, mechanistic states': 'ridge on mechanistic states, no priors',
              'NN ensemble': 'neural network, 2 hidden layers (DL)'}

D, _ = load_cal(); D = add_bench_features(D)
BATCHES = list(D.batch)


def subsets():
    rng = np.random.default_rng(SEED); out = []
    for n in NS:
        if n == 13:
            for i, b in enumerate(BATCHES): out.append((n, i, tuple(x for x in BATCHES if x != b)))
            continue
        seen = set()
        while len(seen) < NREP:
            s = tuple(sorted(rng.choice(14, n, replace=False)))
            if s in seen: continue
            seen.add(s); out.append((n, len(seen) - 1, tuple(BATCHES[i] for i in s)))
    return out


def run(task):
    n, rep, trb = task
    tr = D[D.batch.isin(trb)].reset_index(drop=True); te = D[~D.batch.isin(trb)].reset_index(drop=True)
    fits = fit_twin(tr, NIT, seed=1000 * n + 10 * rep)
    pt = predict_twin(fits, te)
    rows = []
    for prop, (col, lg) in PROPS.items():
        y = te[col].values.astype(float)
        preds = {'grey-box model (calibrated)': pt[prop]['med']}
        fbk = {}
        for m, bn in BENCH_NAME.items():
            preds[m], fbk[m] = bench_predict(bn, tr, te, prop)
        preds['same-scale mean'], fbm = same_scale_mean(tr, te, prop)
        for m, p in preds.items():
            for j in range(len(te)):
                rows.append(dict(n_train=n, rep=rep, prop=prop, model=m, batch=te.batch[j], scale=te.scale[j], y=y[j], pred=p[j],
                                 lo=pt[prop]['lo'][j] if m.startswith('grey-box') else np.nan, hi=pt[prop]['hi'][j] if m.startswith('grey-box') else np.nan,
                                 fallback=bool(fbk.get(m, False)) or (m == 'same-scale mean' and bool(fbm[j])),
                                 n_pilot_train=int((tr.pilot == 1).sum())))
    return rows


if __name__ == '__main__':
    t0 = time.time()
    tasks = subsets()
    # prior-only grey-box model: one fit (targets masked), predictions for every calibration batch
    po = predict_twin(fit_twin(D, NIT, seed=77, prior_only=True), D)
    with Pool(min(22, len(tasks))) as pool:
        res = pool.map(run, tasks, chunksize=1)
    P = pd.DataFrame([r for rr in res for r in rr])
    # prior-only rows for the same held-out sets
    extra = []
    for n, rep, trb in tasks:
        te = D[~D.batch.isin(trb)]
        for prop, (col, _) in PROPS.items():
            for j in te.index:
                extra.append(dict(n_train=n, rep=rep, prop=prop, model='prior-only grey-box model', batch=D.batch[j], scale=D.scale[j], y=D[col][j],
                                  pred=po[prop]['med'][j], lo=po[prop]['lo'][j], hi=po[prop]['hi'][j], fallback=False,
                                  n_pilot_train=int(D[D.batch.isin(trb)].pilot.sum())))
    P = to_spec_units(pd.concat([P, pd.DataFrame(extra)], ignore_index=True))      # D_z, PDI in x spec
    P['abs_err'] = (P.pred - P.y).abs()
    P.to_csv(OUTX + 'a1_learning_curve_pred.csv', index=False)
    F = P.groupby(['n_train', 'rep', 'prop', 'model']).agg(MAE=('abs_err', 'mean'), n_test=('abs_err', 'size'), any_fallback=('fallback', 'any'),
                                                           cover90=('y', lambda s: np.nan)).reset_index()
    cov = P[P.model.str.contains('grey-box')].assign(inb=lambda d: (d.y >= d.lo) & (d.y <= d.hi)).groupby(['n_train', 'rep', 'prop', 'model']).inb.mean()
    F = F.drop(columns='cover90').merge(cov.rename('cover90').reset_index(), how='left')
    base = F[F.model == 'same-scale mean'].set_index(['n_train', 'rep', 'prop']).MAE
    F['ratio'] = F.MAE / F.set_index(['n_train', 'rep', 'prop']).index.map(base).values
    F.to_csv(OUTX + 'a1_learning_curve_folds.csv', index=False)
    S = F.groupby(['prop', 'model', 'n_train']).agg(MAE_mean=('MAE', 'mean'), MAE_median=('MAE', 'median'), ratio_median=('ratio', 'median'),
                                                    ratio_q25=('ratio', lambda r: r.quantile(.25)), ratio_q75=('ratio', lambda r: r.quantile(.75)),
                                                    frac_better_than_mean=('ratio', lambda r: float((r < 1).mean())), cover90=('cover90', 'mean'),
                                                    n_folds=('MAE', 'size'), folds_with_fallback=('any_fallback', 'sum')).reset_index()
    bm = S[S.model == 'same-scale mean'].set_index(['prop', 'n_train']).MAE_mean
    S['ratio_of_mean_MAE'] = S.MAE_mean / S.set_index(['prop', 'n_train']).index.map(bm).values
    S.to_csv(OUTX + 'a1_learning_curve_summary.csv', index=False)
    pd.set_option('display.width', 250)
    print(S.round(4).to_string(index=False))
    print(f'done {time.time() - t0:.0f}s, NIT {NIT}, tasks {len(tasks)}')
