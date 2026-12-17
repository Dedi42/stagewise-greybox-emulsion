"""MCMC convergence diagnostics: 4 adaptive-Metropolis chains per block from dispersed starts, rank-normalized split R-hat and
bulk/tail effective sample size (Vehtari et al. 2021), Monte Carlo standard error of the posterior mean.  Output: out/mcmc_diagnostics.csv"""
import numpy as np, pandas as pd, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import stage_twin as st
from scipy.stats import norm, rankdata
OUT = st.HERE + '/out/'
D, Q = st.load(); D.loc[D.batch == 'B8', 'Tg'] = -1.67
V = pd.read_csv(OUT + 'visc_set.csv')
QCall = Q.pivot_table(index='batch', columns='station', values='Dz')
Sx = pd.DataFrame({'batch': QCall.index, 'Dz_AC': QCall['AC'].values, 'Dz_FP': QCall['FP'].values, 'Dz_DO': QCall['DO'].values})
Sx = Sx[Sx.Dz_AC.notna() & (Sx.Dz_FP.notna() | Sx.Dz_DO.notna()) & (Sx.batch != 'B2')]
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000


def split_chains(x):                       # x: chains x draws
    n = x.shape[1] // 2
    return np.vstack([x[:, :n], x[:, n:2 * n]])


def rhat_basic(x):
    m, n = x.shape; W = x.var(axis=1, ddof=1).mean(); B = n * x.mean(axis=1).var(ddof=1)
    return np.sqrt(((n - 1) / n * W + B / n) / W)


def rank_norm(x):
    r = rankdata(x.ravel()).reshape(x.shape); return norm.ppf((r - 3 / 8) / (x.size + 1 / 4))


def ess(x):                                # Geyer initial monotone sequence on multi-chain autocorrelation
    m, n = x.shape; xc = x - x.mean(axis=1, keepdims=True)
    acov = np.array([np.correlate(c, c, 'full')[n - 1:] / n for c in xc])
    W = x.var(axis=1, ddof=1).mean(); vplus = (n - 1) / n * W + x.mean(axis=1).var(ddof=1)
    rho = 1 - (W - acov.mean(axis=0)) / vplus; rho[0] = 1
    s, t = 0.0, 0; prev = np.inf
    while t + 1 < n:
        p = rho[t] + rho[t + 1]
        if p < 0: break
        p = min(p, prev); s += p; prev = p; t += 2
    tau = -1 + 2 * s
    return m * n / max(tau, 1e-9)


def diag(chains):                          # chains: list of arrays (draws,) for one parameter
    x = np.array(chains); xs = split_chains(x)
    rh = max(rhat_basic(rank_norm(xs)), rhat_basic(rank_norm(np.abs(xs - np.median(xs)))))
    eb = ess(rank_norm(xs)); q05, q95 = np.quantile(xs, [0.05, 0.95])
    et = min(ess((xs <= q05).astype(float)), ess((xs <= q95).astype(float)))
    return rh, eb, et, xs.std() / np.sqrt(eb)


blocks = {'Dz_reactor': (st.DzBlock, D), 'PDI': (lambda: st.PDIBlock(D, free_scale=True), D),
          'lump': (st.LumpBlock, D[D.pilot == 1].reset_index(drop=True)), 'Tg': (st.TgBlock, D), 'pH_AC': (st.PHBlock, D),
          'visc': (st.ViscBlock, V), 'strip': (st.StripBlock, Sx)}
rows = []
for name, (mk, data) in blocks.items():
    ch = []
    for c in range(4):
        b = mk(); b.miss_ref = data.batch.values; x0 = np.array(b.x0, float); rng = np.random.default_rng(100 + c)
        for _ in range(50):                 # dispersed start inside the prior support
            x1 = x0 + rng.normal(0, 0.15, x0.size) * np.maximum(np.abs(x0), 0.05)
            if np.isfinite(b.logpost(x1, data)): break
        else: x1 = x0
        b.x0 = list(x1); b.fit(data, n=NIT, seed=200 + c); ch.append(b.chain)
    for k, p in enumerate(b.names):
        rh, eb, et, se = diag([c_[:, k] for c_ in ch])
        rows.append(dict(block=name, param=p, Rhat=rh, ESS_bulk=eb, ESS_tail=et, MCSE_mean=se,
                         mean=np.mean([c_[:, k].mean() for c_ in ch]), draws=sum(len(c_) for c_ in ch)))
    print(name, 'max Rhat', max(r['Rhat'] for r in rows if r['block'] == name).round(3),
          'min bulk ESS', int(min(r['ESS_bulk'] for r in rows if r['block'] == name)))
# X block (conversion) with the lump block of the full calibration
lb = st.LumpBlock().fit(D[D.pilot == 1].reset_index(drop=True), n=NIT, seed=3)
ch = []
for c in range(4):
    b = st.XBlock(lump=lb); x0 = np.array(b.x0, float); rng = np.random.default_rng(300 + c)
    for _ in range(50):
        x1 = x0 + rng.normal(0, 0.15, x0.size) * np.maximum(np.abs(x0), 0.05)
        if np.isfinite(b.logpost(x1, D)): break
    else: x1 = x0
    b.x0 = list(x1); b.fit(D, n=NIT, seed=400 + c); ch.append(b.chain)
for k, p in enumerate(b.names):
    rh, eb, et, se = diag([c_[:, k] for c_ in ch])
    rows.append(dict(block='X_end', param=p, Rhat=rh, ESS_bulk=eb, ESS_tail=et, MCSE_mean=se, mean=np.mean([c_[:, k].mean() for c_ in ch]), draws=sum(len(c_) for c_ in ch)))
print('X_end max Rhat', round(max(r['Rhat'] for r in rows if r['block'] == 'X_end'), 3), 'min ESS', int(min(r['ESS_bulk'] for r in rows if r['block'] == 'X_end')))
R = pd.DataFrame(rows); R.to_csv(OUT + 'mcmc_diagnostics.csv', index=False); print(R.round(3).to_string(index=False))
