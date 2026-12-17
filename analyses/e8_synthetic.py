"""E8 (additional analysis): can synthetic data rescue data-driven models on 14 batches?
Same LOBO folds, targets, transforms and metrics as stage_twin/bench_ml.py / Table 3 (D_z MAPE %, PDI MAE in x PDI_spec, X MAE).
Synthetic generators (all re-built inside each fold from the 13 training batches only, or from no data at all):
  data-only : (i) Gaussian KDE jitter of the 13 training rows (inputs + target);  (ii) small tabular GAN (PyTorch, 2x32 MLPs)
              trained on the 13 standardized rows. These carry no information beyond the 13 batches.
  theory    : 'prior-predictive' batches: recipes drawn uniformly inside the training ranges, submodel constants drawn from
              the literature PRIORS (no plant data; intercepts fixed at nominal values), targets = submodel output + prior scatter.
Learners: ridge, random forest, neural network (sklearn MLP 32-16, 5 seeds) trained on plant (+ synthetic, total synthetic
weight = plant weight); 'theory-pretrained NN': PyTorch MLP pretrained on 4000 theory batches, then fine-tuned on the 13 plant
batches with an L2 pull to the pretrained weights. Output: analyses/out/e8_synthetic.csv, e8_synthetic_pred.csv (D_z, PDI in
specification units)."""
import warnings, numpy as np, pandas as pd, sys, torch
warnings.filterwarnings('ignore'); torch.set_num_threads(4)
from common_analyses import OUT, RES, st, pc
from sklearn.linear_model import RidgeCV
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler
D, _ = st.load(); D = D.set_index('batch', drop=False); D['pilot_f'] = D.pilot.astype(float); D['t_sh'] = D.t_shot.fillna(pc.ref('t_shot_min'))
RAW = ['SP0', 'SPaq', 'DFaq', 'DF_shot', 't_sh', 'rpm_seed', 'seed_ext', 'KCl', 'feed_h', 'water_MO', 'IA_late', 'pilot_f']
Bm = pd.read_csv(OUT / 'bench_ml.csv')
# ---------------- prior samples of each submodel (no data): adaptive Metropolis on the prior only
def prior_chain(blk, pin):
    lp = lambda t: blk.prior(t) + sum(st.norm_lp(t[i], v, 0.01) for i, v in pin.items())
    ch, _ = st.amcmc(lp, blk.x0, n=30000, seed=9); return ch[::10]
Dz0 = st.DzBlock(); cz = prior_chain(Dz0, {0: np.log(pc.size('Dz_ref_nm'))})
Pd0 = st.PDIBlock(D.reset_index(drop=True), True); cp = prior_chain(Pd0, {})
X0 = st.XBlock(lump=None); cx = prior_chain(X0, {})
rng0 = np.random.default_rng(0)
def theory_batches(tr, n, prop, rng):
    T = tr.iloc[rng.integers(0, len(tr), n)].copy().reset_index(drop=True)
    for c in ['SP0', 'SPaq', 'DFaq', 'DF_shot', 't_sh', 'rpm_seed', 'seed_ext', 'KCl', 'feed_h']:
        lo, hi = tr[c].min(), tr[c].max(); T[c] = rng.uniform(lo, hi, n) if hi > lo else lo
    T['pilot_f'] = rng.integers(0, 2, n).astype(float); T['pilot'] = T.pilot_f.astype(int)
    T['scale'] = np.where(T.pilot == 1, 'pilot', 'prod'); T['t_shot'] = T.t_sh
    T['kd_seed'] = 1.0; T['rho_s'] = T.SP0; T['S0'] = T.NF0 + T.DF0
    T['theta'] = [st.theta_mix(s, r) for s, r in zip(T.scale, T.rpm_seed)]; T['t_cook'] = st.t_cook(T.feed_h)
    T['SC_mb100'] = [st.solids_mb(r, 1.0) for _, r in T.iterrows()]; T['lump_pct'] = 0.0
    if prop == 'Dz': ch, blk = cz, Dz0
    elif prop == 'PDI': ch, blk = cp, st.PDIBlock(T, True); blk.miss = []; blk.miss_ref = np.array([])
    else: ch, blk = cx, X0; blk._L = np.zeros(n)
    th = ch[rng.integers(0, len(ch), n)]
    y = np.array([blk.mu(th[i], T.iloc[[i]])[0] for i in range(n)]) + rng.normal(size=n) * th[:, -1]
    return T[RAW].values.astype(float), y
def kde(Xy, n, rng, bw=0.3):
    sd = Xy.std(0) + 1e-9; i = rng.integers(0, len(Xy), n); return Xy[i] + rng.normal(size=(n, Xy.shape[1])) * sd * bw
def gan(Xy, n, seed):
    torch.manual_seed(seed); mu, sd = Xy.mean(0), Xy.std(0) + 1e-9; Z = torch.tensor((Xy - mu) / sd, dtype=torch.float32); d = Z.shape[1]
    G = torch.nn.Sequential(torch.nn.Linear(8, 32), torch.nn.ReLU(), torch.nn.Linear(32, 32), torch.nn.ReLU(), torch.nn.Linear(32, d))
    Dn = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.LeakyReLU(0.2), torch.nn.Linear(32, 32), torch.nn.LeakyReLU(0.2), torch.nn.Linear(32, 1))
    oG = torch.optim.Adam(G.parameters(), 2e-3, betas=(0.5, 0.9)); oD = torch.optim.Adam(Dn.parameters(), 2e-3, betas=(0.5, 0.9)); bce = torch.nn.BCEWithLogitsLoss()
    for it in range(1500):
        f = G(torch.randn(len(Z), 8)); lD = bce(Dn(Z), torch.ones(len(Z), 1)) + bce(Dn(f.detach()), torch.zeros(len(Z), 1))
        oD.zero_grad(); lD.backward(); oD.step()
        lG = bce(Dn(G(torch.randn(len(Z), 8))), torch.ones(len(Z), 1)); oG.zero_grad(); lG.backward(); oG.step()
    with torch.no_grad(): return G(torch.randn(n, 8)).numpy() * sd + mu
def learners():
    return {'ridge': lambda: RidgeCV(alphas=np.logspace(-3, 3, 25)),
            'random forest': lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=2, random_state=0),
            'neural network': 'mlp'}
def fit_pred(mk, X, y, w, Xte):
    v = X.std(0) > 1e-6; sx = StandardScaler().fit(X[:, v]); Xs, Xt = sx.transform(X[:, v]), sx.transform(Xte[:, v])
    mu, sd = np.average(y, weights=w), y.std() + 1e-12; z = (y - mu) / sd
    if mk == 'mlp':   # sklearn MLP has no sample weights: replicate plant rows to equal total synthetic weight
        rep = np.round(w / w.min()).astype(int); Xs2 = np.repeat(Xs, rep, 0); z2 = np.repeat(z, rep)
        p = np.mean([MLPRegressor(hidden_layer_sizes=(32, 16), alpha=1.0, solver='lbfgs', max_iter=3000, random_state=s).fit(Xs2, z2).predict(Xt) for s in range(5)], 0)
    else: p = mk().fit(Xs, z, sample_weight=w).predict(Xt)
    return p * sd + mu
def pretrained_nn(Xs_syn, ys, Xp, yp, Xte, seed):
    torch.manual_seed(seed); sx = StandardScaler().fit(np.vstack([Xs_syn, Xp])); v = sx.scale_ > 1e-6
    A = lambda X: torch.tensor(sx.transform(X)[:, v], dtype=torch.float32); d = int(v.sum())
    mu, sd = ys.mean(), ys.std() + 1e-12
    net = torch.nn.Sequential(torch.nn.Linear(d, 32), torch.nn.Tanh(), torch.nn.Linear(32, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1))
    o = torch.optim.Adam(net.parameters(), 3e-3); Xa, ya = A(Xs_syn), torch.tensor((ys - mu) / sd, dtype=torch.float32)[:, None]
    for ep in range(400):
        o.zero_grad(); l = ((net(Xa) - ya) ** 2).mean(); l.backward(); o.step()
    w0 = [p.detach().clone() for p in net.parameters()]; o = torch.optim.Adam(net.parameters(), 1e-3)
    Xb, yb = A(Xp), torch.tensor((yp - mu) / sd, dtype=torch.float32)[:, None]
    for ep in range(300):
        o.zero_grad(); l = ((net(Xb) - yb) ** 2).mean() + 1.0 * sum(((p - q) ** 2).sum() for p, q in zip(net.parameters(), w0)) / len(yp)
        l.backward(); o.step()
    with torch.no_grad(): return net(A(Xte)).numpy().ravel() * sd + mu
def met(y, p, k): return 100 * np.mean(abs(p - y) / y) if k == 'Dz' else np.mean(abs(p - y))
rows, preds = [], []
for prop, col, f, fi in [('Dz', 'Dz_end', np.log, np.exp), ('PDI', 'PDI_end', np.log, np.exp), ('X', 'X_end', lambda z: z, lambda z: z)]:
    L = pd.read_csv(OUT / ({'Dz': 'lobo_Dz_reactor', 'PDI': 'lobo_PDI', 'X': 'lobo_X_end'}[prop] + '.csv')); bs = L.batch.values
    Dd = D.loc[bs]; X = Dd[RAW].values.astype(float); y = f(Dd[col].values.astype(float)); P = {}
    for i, b in enumerate(bs):
        tr = np.arange(len(bs)) != i; Xtr, ytr, Xte = X[tr], y[tr], X[i:i + 1]; rng = np.random.default_rng(100 + i); ntr = tr.sum()
        Ts, ts = theory_batches(Dd.iloc[np.where(tr)[0]], 400, prop, rng)
        ts = ts - ts.mean() + ytr.mean() if prop != 'X' else ts        # theory gives effects; level taken from the plant batches
        Kd = kde(np.column_stack([Xtr, ytr]), 400, rng); Gd = gan(np.column_stack([Xtr, ytr]), 400, 100 + i)
        for gname, Sx, Sy in [('none', None, None), ('data-only KDE', Kd[:, :-1], Kd[:, -1]), ('data-only GAN', Gd[:, :-1], Gd[:, -1]),
                              ('theory (priors)', Ts, ts)]:
            for lname, mk in learners().items():
                if Sx is None: XX, yy, ww = Xtr, ytr, np.ones(ntr)
                else: XX, yy = np.vstack([Xtr, Sx]), np.concatenate([ytr, Sy]); ww = np.concatenate([np.ones(ntr), np.full(len(Sy), ntr / len(Sy))])
                P.setdefault((lname, gname), np.zeros(len(bs)))[i] = fit_pred(mk, XX, yy, ww, Xte)[0]
        T4, t4 = theory_batches(Dd.iloc[np.where(tr)[0]], 4000, prop, rng); t4 = t4 - t4.mean() + ytr.mean() if prop != 'X' else t4
        P.setdefault(('theory-pretrained NN (fine-tuned)', 'theory (priors)'), np.zeros(len(bs)))[i] = np.mean([pretrained_nn(T4, t4, Xtr, ytr, Xte, s)[0] for s in range(3)])
        print(prop, b, flush=True)
    base = Bm[(Bm.property == prop) & (Bm.model == 'same-scale mean (classical)')].error.values[0]
    u = pc.spec_unit(prop)                                     # PDI errors in x PDI_spec (as bench_ml.csv); D_z MAPE and X unchanged
    tw = L.med.values; yy0 = fi(y) / u
    rows.append(dict(property=prop, learner='stage-wise Bayesian model (Table 3)', synthetic='–', error=met(yy0, fi(tw) / u, prop), ratio=met(yy0, fi(tw) / u, prop) / base))
    for (ln, gn), p in P.items():
        e = met(yy0, fi(p) / u, prop); rows.append(dict(property=prop, learner=ln, synthetic=gn, error=e, ratio=e / base))
        for b, a, q in zip(bs, yy0, fi(p) / u): preds.append(dict(property=prop, learner=ln, synthetic=gn, batch=b, y=a, pred=q))
R = pd.DataFrame(rows); R.to_csv(RES / 'e8_synthetic.csv', index=False); pd.DataFrame(preds).to_csv(RES / 'e8_synthetic_pred.csv', index=False)
pd.set_option('display.width', 220); print(R.pivot_table(index=['learner', 'synthetic'], columns='property', values='ratio').round(2).to_string())
