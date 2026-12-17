"""Shared helpers of the decision-rule checks (normalized public copy of the review-stage helper module).
Read-only use of the frozen model (stage_twin.py, forward.py, the withheld out/posteriors.pkl). Absolute values are normalized
at run time with the private constants (pc.*; never written to outputs): D_z / D_spec, PDI / PDI_spec, eta / eta_spec,
recipe levers x ref, seed temperature as dT from the reference."""
import numpy as np, pandas as pd
from common_analyses import OUT, st, fw, pc, check_frozen

POST = OUT / 'posteriors.pkl'


def spec_values():
    """D_spec, PDI_spec, eta_spec, X_spec from the private constants"""
    return pc.spec('Dz_nm'), pc.spec('PDI'), pc.spec('eta_mPas'), pc.spec('X_pct')


def frozen_blocks(D=None):
    check_frozen(POST)
    D = D if D is not None else st.load()[0]
    return fw.load_blocks(path=str(POST), D=D), D


def recipe_rows(D, specs):
    """specs: list of dicts with SP0_rel, SPaq_rel, tsh_rel, dT (K), N_seed_rel (default 1 = reference). B12 protocol otherwise."""
    ref = D[D.batch == 'B12'].copy()
    R = pd.concat([ref] * len(specs), ignore_index=True)
    pc.set_levers(R, SP0_rel=np.array([s.get('SP0_rel', 1.0) for s in specs]), SPaq_rel=np.array([s.get('SPaq_rel', 1.0) for s in specs]),
                  t_shot_rel=np.array([s.get('tsh_rel', 1.0) for s in specs]), N_seed_rel=np.array([s.get('N_seed_rel', 1.0) for s in specs]),
                  dT_seed_mean20_K=np.array([s.get('dT', 0.0) for s in specs]))
    return R.drop(columns=['kd_seed'], errors='ignore')


def items(o, n=None):
    """the four P4 items exactly as external_scores.py / frozen forecast (limits inclusive)"""
    DZS, PDIS, ETAS, XS = spec_values()
    n = n or min(len(o[k]) for k in ['Dz_reactor', 'PDI', 'X_end', 'visc_final'])
    a = o['Dz_reactor'][:n] <= DZS; b = o['PDI'][:n] <= PDIS; c = o['X_end'][:n] >= XS; v = o['visc_final'][:n] <= ETAS
    return a, b, c, v


def sim4(B, R, sc_final=None, seed=7, noise=True):
    """forward.simulate truncated after viscosity (same equations and the same order of random draws, so the D_z, PDI, X and
    viscosity samples are identical to forward.simulate with the same seed). sc_final: product solids (%) of the viscosity
    item, default the private mid-window value (as forward.simulate)."""
    if sc_final is None: sc_final = pc.spec('eta_eval_solids_pct')
    rng = np.random.default_rng(seed)
    R = fw.prepare(R).reset_index(drop=True)
    for c in ['lump_pct', 'X_end', 'Tg', 'Dz_end', 'PDI_end']:
        if c not in R: R[c] = np.nan
    n = min(len(B['Dz'].chain), len(B['PDI'].chain)); out = {}
    zD = B['Dz'].predict(R, sigma=noise, rng=rng)[:n]; out['Dz_reactor'] = np.exp(zD)
    zP = B['PDI'].predict(R, sigma=noise, rng=rng)[:n]; out['PDI'] = np.exp(zP)
    zL = B['lump'].predict(R, sigma=noise, rng=rng)
    xc = B['X'].chain; m = min(n, len(xc), len(zL))
    L = np.where(R.pilot.values[None, :] == 1, np.exp(zL[:m]), 0.0)
    spt = ((R.SP0.values + R.SPaq.values) / pc.ref('SPtot_phm'))[None, :]
    bI = xc[:m, 3:4] if xc.shape[1] == 5 else 0.0
    X = (100 - np.exp(xc[:m, 0:1]) * spt ** (-bI) * np.exp(-xc[:m, 1:2] * (R.t_cook.values[None, :] - st.t_cook_ref())) - xc[:m, 2:3] * L)
    if noise: X = X + rng.normal(size=X.shape) * xc[:m, -1:]
    out['X_end'] = np.minimum(X, 100.0)
    g = B['strip'].chain; k = min(len(g), n)
    zf = g[:k, 0:1] + g[:k, 1:2] * np.log(out['Dz_reactor'][:k] / pc.size('Dz_strip_centre_nm'))
    if noise: zf = zf + rng.normal(size=zf.shape) * g[:k, 2:3]
    out['Dz_final'] = out['Dz_reactor'][:k] * np.exp(zf)
    v = B['visc'].chain; k2 = min(len(v), k)
    w = sc_final / 100; phi = w / (w + (1 - w) / 0.997 * 0.98)
    dl, pm, s = v[:k2, 0:1], v[:k2, 1:2], v[:k2, 2:3]
    pe_raw = phi * (1 + dl / (out['Dz_final'][:k2] / 2)) ** 3
    pe = np.minimum(pe_raw, pm * 0.999)
    lv = np.log(st.ETA_W) - 2.5 * pm * np.log(1 - pe / pm)
    eps = rng.normal(size=lv.shape) * s if noise else 0.0
    out['visc_final'] = np.exp(lv + eps)
    out['_pe_raw'] = pe_raw; out['_pm'] = np.broadcast_to(pm, pe_raw.shape); out['_eps_visc'] = eps
    out['_visc_mean_ln'] = lv
    return out
