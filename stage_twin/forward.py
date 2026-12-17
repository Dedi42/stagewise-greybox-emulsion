"""Forward propagation of the calibrated stage-wise grey-box model: recipe rows -> posterior predictive samples of every property."""
import numpy as np, pandas as pd, pickle
import stage_twin as st, private_constants as pc

def pkl_key(P, k):
    """key of block k in a posterior dict; the conversion block of the hash-locked frozen file carries the key of the original
    run (the one starting with 'X')"""
    if k in P or k != 'X_end': return k
    return next(c for c in P if c.startswith('X'))


def load_blocks(path=st.HERE + '/out/posteriors.pkl', D=None):
    P = pickle.load(open(path, 'rb'))
    D = D if D is not None else st.load()[0]
    B = dict(Dz=st.DzBlock(), PDI=st.PDIBlock(D, True), lump=st.LumpBlock(), Tg=st.TgBlock(), pH=st.PHBlock(),
             visc=st.ViscBlock(), strip=st.StripBlock())
    keymap = dict(Dz='Dz_reactor', PDI='PDI', lump='lump', Tg='Tg', pH='pH_AC', visc='visc', strip='strip')
    for k, b in B.items():
        b.names, b.chain = P[keymap[k]]
    # conversion block: key 'X_end'; the hash-locked frozen file uses the conversion key of the original run (the key starting with 'X')
    kx = pkl_key(P, 'X_end')
    xb = st.XBlock(lump=B['lump']); xb.names, xb.chain = P[kx]; B['X'] = xb
    return B

def prepare(R):
    """derive mechanistic intermediates for arbitrary recipe rows (same definitions as stage_twin.load).
    Seed temperature: column dT_seed_mean20 (mean over the early seed stage, the first five points of the logged seed-stage
    profile, K from T_ref) if present,
    else kd_seed if present, else the reference temperature."""
    R = R.copy()
    R['scale'] = st.norm_scale(R.scale)
    R['pilot'] = (R.scale == 'pilot').astype(int)
    if 'dT_seed_mean20' in R:
        R['kd_seed'] = [st.kd_ratio(t) if np.isfinite(t) else 1.0 for t in R.dT_seed_mean20]
    elif 'kd_seed' not in R:
        R['kd_seed'] = 1.0
    R['rho_s'] = R.SP0 * R.kd_seed
    R['S0'] = R.NF0 + R.DF0
    R['theta'] = [st.theta_mix(s, r) for s, r in zip(R.scale, R.rpm_seed)]
    R['t_cook'] = st.t_cook(R.feed_h)
    R['SC_mb100'] = [st.solids_mb(r, 1.0) for _, r in R.iterrows()]
    return R

def simulate(B, R, sc_final=None, seed=7, noise=True):
    """returns dict of arrays (n_samples x n_rows). noise=True gives predictive (batch-to-batch) spread,
    noise=False the posterior uncertainty of the mean response only. sc_final: product solids (%) at which the viscosity is
    evaluated; default the mid-window value of the specification (private)."""
    if sc_final is None: sc_final = pc.spec('eta_eval_solids_pct')
    rng = np.random.default_rng(seed)
    R = prepare(R).reset_index(drop=True)
    for c in ['lump_pct', 'X_end', 'Tg', 'Dz_end', 'PDI_end']:
        if c not in R: R[c] = np.nan
    n = min(len(B['Dz'].chain), len(B['PDI'].chain))
    out = {}
    zD = B['Dz'].predict(R, sigma=noise, rng=rng)[:n]; out['Dz_reactor'] = np.exp(zD)
    zP = B['PDI'].predict(R, sigma=noise, rng=rng)[:n]; out['PDI'] = np.exp(zP)
    zL = B['lump'].predict(R, sigma=noise, rng=rng)
    out['lump_pilot'] = np.exp(zL[:n])
    # conversion: lump contribution only at pilot scale (production coagulum is not measured as lumps)
    xc = B['X'].chain; m = min(n, len(xc), len(zL))
    L = np.where(R.pilot.values[None, :] == 1, np.exp(zL[:m]), 0.0)
    spt = ((R.SP0.values + R.SPaq.values) / pc.ref('SPtot_phm'))[None, :]
    bI = xc[:m, 3:4] if xc.shape[1] == 5 else 0.0                 # initiator exponent (5-parameter block)
    X = (100 - np.exp(xc[:m, 0:1]) * spt ** (-bI) * np.exp(-xc[:m, 1:2] * (R.t_cook.values[None, :] - st.t_cook_ref())) - xc[:m, 2:3] * L)
    if noise: X = X + rng.normal(size=X.shape) * xc[:m, -1:]
    out['X_end'] = np.minimum(X, 100.0)
    # solids at end of reaction (mass balance with the sampled conversion) and water removal to the product solids
    SC = np.array([[st.solids_mb(r, x / 100) for x in out['X_end'][:, j]] for j, r in R.iterrows()]).T
    out['SC_end'] = SC
    out['water_removed_pct'] = 100 * (1 - SC / sc_final)          # % of reactor latex mass to strip/concentrate
    # final-product size: reactor discharge (AC) size ~ reactor end-of-batch size, then stripping/concentration aggregation
    g = B['strip'].chain; k = min(len(g), n)
    zf = g[:k, 0:1] + g[:k, 1:2] * np.log(out['Dz_reactor'][:k] / pc.size('Dz_strip_centre_nm'))
    if noise: zf = zf + rng.normal(size=zf.shape) * g[:k, 2:3]
    out['Dz_final'] = out['Dz_reactor'][:k] * np.exp(zf)
    # viscosity of the final product at sc_final solids
    v = B['visc'].chain; k2 = min(len(v), k)
    w = sc_final / 100; phi = w / (w + (1 - w) / 0.997 * 0.98)
    dl, pm, s = v[:k2, 0:1], v[:k2, 1:2], v[:k2, 2:3]
    pe = np.minimum(phi * (1 + dl / (out['Dz_final'][:k2] / 2)) ** 3, pm * 0.999)
    lv = np.log(st.ETA_W) - 2.5 * pm * np.log(1 - pe / pm)
    if noise: lv = lv + rng.normal(size=lv.shape) * s
    out['visc_final'] = np.exp(lv)
    # Tg with sampled conversion
    tg = B['Tg'].chain; k3 = min(len(tg), len(out['X_end']))
    T = np.empty((k3, len(R)))
    for i in range(k3):
        Ri = R.copy(); Ri['X_end'] = out['X_end'][i]
        T[i] = B['Tg'].fox(Ri, tg[i, 1]) + tg[i, 0]
    if noise: T = T + rng.normal(size=T.shape) * tg[:k3, 2:3]
    out['Tg'] = T
    # discharge pH (posterior of the released-acid fraction), sub-sampled because the charge balance is slow
    ph = B['pH'].chain[::max(1, len(B['pH'].chain) // 200)]
    pHs = np.array([B['pH'].solve(R, np.exp(t[0])) for t in ph])
    if noise: pHs = pHs + rng.normal(size=pHs.shape) * ph[:, 1:2]
    out['pH_AC'] = pHs
    return out

def SPEC():
    """specification limits (lower, upper) per output, from the private constants (product specification)"""
    s = pc.spec
    return dict(SC_final=tuple(s('solids_pct')), visc_final=(None, s('eta_mPas')), Dz_final=(None, s('Dz_nm')),
                Dz_reactor=(None, s('Dz_nm')), PDI=(None, s('PDI')), X_end=(s('X_pct'), None), lump_pilot=(None, s('coagulum_pct')))


def meets(out, keys=('Dz_reactor', 'PDI', 'X_end', 'visc_final'), n=None):
    """boolean draws x rows: every listed item inside its specification (the 'all four' items by default)"""
    S = SPEC(); n = n or min(len(out[k]) for k in keys); ok = None
    for k in keys:
        lo, hi = S[k]; a = out[k][:n]; m = np.ones_like(a, bool)
        if lo is not None: m &= a >= lo
        if hi is not None: m &= a <= hi
        ok = m if ok is None else ok & m
    return ok


def p_spec(out):
    res = {}
    for k, (lo, hi) in SPEC().items():
        if k not in out: continue
        a = out[k]; ok = np.ones_like(a, bool)
        if lo is not None: ok &= a >= lo
        if hi is not None: ok &= a <= hi
        res[k] = ok.mean(axis=0)
    return res
