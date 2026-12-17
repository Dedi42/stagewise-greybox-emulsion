"""Stage-wise, physics-structured, Bayesian-calibrated grey-box model for the carboxylated SBR (XSB) latex grade.
(`stage_twin` is the code name of the stage-wise grey-box model.)

Causal chain:  recipe/process levers X  ->  mechanistic intermediate states  ->  product properties Y
  seed stage  : radical flux rho_s (SP0, k_d(T_seed)), emulsifier S0, external seed, KCl, mixing time theta_mix, shot time t_shot
  feed stage  : fed initiator SPaq, fed / shot emulsifier (DFaq, DF_shot), feed time
  finishing   : cook-out time, stripping/deodorisation, concentration, neutralisation

Blocks (each with few, physically meaningful parameters, calibrated modularly):
  B1 particle number / size  : Smith-Ewart N_p ~ rho^a S^b (+ exact external-seed count) and D = (6 V_p / pi N_p)^(1/3)
  B2 PDI (nucleation width)  : PDI ~ t_nuc^2;  t_nuc ~ rho^-0.4 (Smith-Ewart);  extended by t_shot and theta_mix;
                               secondary nucleation from fed initiator and late emulsifier
  B3 coagulum (pilot lumps)  : log-linear in seed radical deficit and late emulsifier
  B4 conversion              : starved-feed cook-out decay + gravimetric loss of wet lumps (lump solids fraction alpha)
  B5 solids                  : exact recipe mass balance (end of reaction) + water removal to the product solids window
  B6 stripping growth        : aggregation from reactor discharge to final product (log-ratio, random effect)
  B7 viscosity               : Krieger-Dougherty with hydrated carboxyl shell delta
  B8 Tg                      : Fox over all comonomers, BD-depleted polymer composition at X < 100 %, network offset
  B9 pH                      : discharge pH from persulfate-derived strong acid + carboxyl buffer; NaOH demand calculator

Confidential: recipe-level inputs are read from local files only (data/, not distributed). The model works in plant units,
because the frozen posterior (frozen_forecast/posteriors.pkl) is in plant units; every reference level, plant range,
specification limit, geometry and centring constant comes from private_constants.py (config/private_constants.json, not
distributed). Scales are labelled 'pilot' and 'prod' (production).
"""
import numpy as np, pandas as pd, os
import private_constants as pc

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = HERE + '/data/'
R_GAS = 8.314
EA_KD = 140e3            # J/mol, persulfate decomposition (Kolthoff & Miller 1951); used only as k_d(T)/k_d(T_ref)

# ------------------------------------------------------------------ inputs
def seed_dt():
    """logged seed-stage temperature profiles of B7-B11, dT = T - T_ref (K), equally spaced over the early seed stage; private (key seed_dT_profiles_K)"""
    return pc.seed_dt_profiles()


def T_REF():
    """reference seed temperature (K), private"""
    return pc.T_ref_C() + 273.15


def kd_ratio_profile(dT):
    """time-averaged k_d over the first five points of the logged seed-stage profile (radical burst window) relative to T_ref; dT profile in K"""
    Tr = T_REF(); T = Tr + np.asarray(dT[:5], float)
    return float(np.mean(np.exp(-EA_KD / R_GAS * (1 / T - 1 / Tr))))


def kd_ratio(dT):
    """k_d(T_ref + dT) / k_d(T_ref)"""
    Tr = T_REF()
    return float(np.exp(-EA_KD / R_GAS * (1 / (Tr + dT) - 1 / Tr)))


# Mixing time, Grenville turbulent correlation theta95 = 5.2 / (N Np^(1/3)) (T/D)^2; impeller D, vessel T and Np per scale from
# the private geometry (config/private_constants.json)
def theta_mix(scale, rpm):
    g = pc.geometry(scale); N = rpm / 60.0
    return 5.2 / (N * g['Po'] ** (1 / 3)) * (g['vessel_T_m'] / g['impeller_D_m']) ** 2      # s


def recipe_constants():
    """fixed recipe amounts (phm) of the mass balance; proprietary, read from data/recipe_constants.json (not distributed)"""
    return pc.recipe_constants()


def solids_mb(r, X):
    """end-of-reaction total solids (wt %) from the recipe mass balance; X fraction"""
    sh = 1.0 if r['DF_shot'] > 0 else 0.0
    C = recipe_constants()
    mon = C['mon_total_phm']
    nonmon = r['NF0'] + r['SP0'] + C['nonmon_fixed_phm'] + r['DFaq'] + r['SPaq'] + C['df_shot_phm'] * sh
    water = (r['water_MO'] + r['NF0'] * C['nf_water_per_phm'] + C['water_fixed_phm'] + r['DFaq'] * C['df_water_per_phm'] + sh * C['water_per_shot_phm'])
    seed = r['seed_ext']
    tot = mon + nonmon + water + seed
    return 100 * (nonmon + X * mon + 0.3 * seed) / tot


def t_cook(feed_h):
    """cook-out time (min) between the end of the feed and the end-of-batch sample"""
    return pc.t_end_min() - (pc.seed_stage_min() + 60 * feed_h)


def t_cook_ref():
    return t_cook(pc.ref('feed_h'))


def norm_scale(s):
    """scale labels of the private data -> 'pilot' / 'prod'"""
    al = {k: v for k, v in pc.scale_aliases().items() if not k.startswith('_')}
    return s.map(lambda v: al.get(v, v))


def load():
    pc.C()                                            # stop early with a clear message if the private constants are missing
    al = pc.column_aliases()
    X = pd.read_csv(DATA + 'X_recipes.csv').rename(columns=al)
    Y = pd.read_csv(DATA + 'Y_finals.csv').rename(columns=al)
    Y.loc[Y.batch == 'B8', 'X_end'] = 96.6           # corrected B8 conversion from the validation records
    Q = pd.read_csv(DATA + 'Y_QC_stations.csv').rename(columns=al)
    D = X.merge(Y, on='batch', how='left')
    D['scale'] = norm_scale(D.scale)
    D['pilot'] = (D.scale == 'pilot').astype(int)
    prof = seed_dt() if any(b in ('B7', 'B8', 'B9', 'B10', 'B11') for b in D.batch) else {}
    D['kd_seed'] = [kd_ratio_profile(prof[b]) if b in prof else 1.0 for b in D.batch]
    D['rho_s'] = D.SP0 * D.kd_seed                     # relative seed-stage radical generation
    D['S0'] = D.NF0 + D.DF0
    D['theta'] = [theta_mix(s, r) for s, r in zip(D.scale, D.rpm_seed)]
    D['t_cook'] = t_cook(D.feed_h)
    D['SC_mb100'] = [solids_mb(r, 1.0) for _, r in D.iterrows()]
    # QC: reactor discharge (AC) and the latest downstream size (FP, else DO)
    piv = Q.pivot_table(index='batch', columns='station', values=['Dz', 'pH', 'visc', 'solids', 'Tg', 'gel'])
    for st in ['AC', 'DO', 'FP']:
        for v in ['Dz', 'pH', 'visc', 'solids']:
            D[f'{v}_{st}'] = D.batch.map(piv[(v, st)]) if (v, st) in piv.columns else np.nan
    D['ac_pH'] = D['pH_AC'].fillna(D['pH_end'])
    return D, Q

# ------------------------------------------------------------------ adaptive Metropolis (Haario et al. 2001)
def amcmc(logp, x0, n=20000, burn=None, seed=0, scale0=0.1):
    burn = int(0.3 * n) if burn is None else burn
    rng = np.random.default_rng(seed); d = len(x0)
    x = np.array(x0, float); lp = logp(x)
    C = np.eye(d) * scale0 ** 2; chain = np.empty((n, d)); acc = 0
    sd = 2.38 ** 2 / d; mean = x.copy(); M2 = np.zeros((d, d))
    for i in range(n):
        if i > 1000:
            Cp = sd * (M2 / (i - 1)) + 1e-10 * np.eye(d)
        else:
            Cp = C
        y = rng.multivariate_normal(x, Cp)
        ly = logp(y)
        if np.log(rng.random()) < ly - lp:
            x, lp = y, ly; acc += 1
        chain[i] = x
        dx = x - mean; mean += dx / (i + 1); M2 += np.outer(dx, x - mean)
    return chain[burn:], acc / n

SD_SCALE = 1.0          # prior-sensitivity: multiply every prior SD (set by prior_sens.py)
SIGN = True             # prior-sensitivity: False drops the physics sign constraints
def norm_lp(x, m, s): return -0.5 * ((x - m) / (s * SD_SCALE)) ** 2
def hn_lp(x, s): return -np.inf if x <= 0 else -0.5 * (x / s) ** 2

# ------------------------------------------------------------------ block definitions
class Block:
    name = ''; names = []; x0 = []
    def prior(self, th): return 0.0
    def mu(self, th, D): raise NotImplementedError
    def y(self, D): raise NotImplementedError
    def loglik(self, th, D):
        y = self.y(D); m = self.mu(th, D); s = th[-1]
        if s <= 0: return -np.inf
        ok = np.isfinite(y)
        r = (y[ok] - m[ok]) / s
        return float(np.sum(-0.5 * r * r - np.log(s)))
    def logpost(self, th, D):
        p = self.prior(th)
        return p + self.loglik(th, D) if np.isfinite(p) else -np.inf
    def fit(self, D, n=20000, seed=0):
        ch, acc = amcmc(lambda t: self.logpost(t, D), self.x0, n=n, seed=seed)
        self.chain, self.acc = ch[::10], acc
        return self
    def predict(self, D, sigma=True, rng=None):
        """posterior predictive samples on the transformed scale (n_samples x n_batches)"""
        rng = rng or np.random.default_rng(1)
        M = np.array([self.mu(t, D) for t in self.chain])
        if sigma: M = M + rng.normal(size=M.shape) * self.chain[:, -1:]
        return M
    def back(self, z): return z      # transformed -> property


class DzBlock(Block):
    """ln Dz_reactor = d0 + d_p*pilot + (1/3) ln(SC/SC_ref) - (1/3) ln N_rel
       ln N_rel = a ln(rho_s/SP0_ref) + b ln(S0/S0_ref) + k_KCl KCl + ln(1 + r_seed),
       r_seed = exact count ratio of the external seed particles: (m_seed/m_pol) (D_ref/d_s)^3
       (plant units; SC_ref, D_ref and the reference levels from private_constants)"""
    name = 'Dz_reactor'; names = ['d0', 'd_pilot', 'a_SE', 'k_KCl', 'ln_ds', 'sigma']
    def __init__(self):
        self.x0 = [np.log(pc.size('Dz_ref_nm')), 0.0, 0.4, 0.0, np.log(pc.seed_d_prior_nm()), 0.06]
        self.kcl_max = pc.range_max('KCl_phm')
    def prior(self, t):
        d0, dp, a, kk, lds, s = t
        # k_KCl: N(0, 0.315) per KCl range, i.e. per range_max phm
        return (norm_lp(dp, 0, 0.2) + norm_lp(a, 0.4, 0.1) + norm_lp(kk, 0, 0.315 / self.kcl_max) + norm_lp(lds, np.log(pc.seed_d_prior_nm()), 0.3)
                + hn_lp(s, 0.1))
    def mu(self, t, D):
        d0, dp, a, kk, lds, s = t
        sc = D.SC_mb100.values / pc.size('SC_ref_pct')
        m_seed = 0.3 * D.seed_ext.values / 100.0
        r_seed = m_seed * (pc.size('Dz_ref_nm') / np.exp(lds)) ** 3
        lnN = (a * np.log(D.rho_s.values / pc.ref('SP0_phm')) + 0.6 * np.log(D.S0.values / pc.ref('S0_phm')) + kk * D.KCl.values
               + np.log1p(r_seed))
        return d0 + dp * D.pilot.values + np.log(sc) / 3 - lnN / 3
    def y(self, D): return np.log(D.Dz_end.values)
    def back(self, z): return np.exp(z)


class PDIBlock(Block):
    """ln PDI = p0 + p_pilot*pilot + b_rho ln(rho_s/SP0_ref) + b_t ln(t_shot/t_shot_ref) + b_mix ln(theta/theta_ref)
                + b_aq ln(SPaq/SPaq_ref) + b_df (DFaq + DF_shot - DF_c) + b_seed seed_ext/seed_ext_max
       theta_ref = blend time at production scale and reference agitation; DF_c = DF centring level (plant units, private).
       t_shot latent (prior N(1, 2/7) x t_shot_ref) where not logged (B6, B12)."""
    name = 'PDI'
    def __init__(self, D, free_scale=True):
        self.free_scale = free_scale
        self.miss = list(np.where(D.t_shot.isna())[0])
        self.names = ['p0', 'p_pilot', 'b_rho', 'b_t', 'b_mix', 'b_aq', 'b_df', 'b_seed'] + \
                     [f't_shot_{D.batch.iloc[i]}' for i in self.miss] + ['sigma']
        self.tsr = pc.ref('t_shot_min'); self.dfr = pc.ref('DFaq_phm')
        # lower bound of the latent shot time and floor of sampled shot times, in the units of t_shot (private constants)
        self.ts_lo, self.ts_floor = pc.t_shot_bounds()
        self.x0 = [np.log(0.8 * pc.spec('PDI')), -0.5, -1.2, 1.0, 0.3, 0.5, 0.35 / self.dfr, -0.1] + [self.tsr] * len(self.miss) + [0.3]
        self.th_ref = theta_mix('prod', pc.ref('rpm_seed'))
    def prior(self, t):
        p0, pp, br, bt, bm, ba, bd, bs = t[:8]; ts = t[8:-1]; s = t[-1]
        if np.any(ts <= self.ts_lo) or (SIGN and (bt < 0 or bm < 0 or ba < 0 or bd < 0 or bs > 0 or br > 0)): return -np.inf
        # beta_rho prior: Smith-Ewart case 2, tau = Np/rho ~ rho^-0.6, so PDI ~ tau^2 ~ rho^-1.2
        # p0 prior centred at 0.8 PDI_spec; b_df: N(0.35, 0.35) per DF_aq,ref; latent shot time N(1, 2/7) x t_shot_ref
        lp = (norm_lp(p0, np.log(0.8 * pc.spec('PDI')), 1.0) + norm_lp(br, -1.2, 0.4) + norm_lp(bt, 1.0, 0.5) + norm_lp(bm, 0.5, 0.5)
              + norm_lp(ba, 0.5, 0.5) + norm_lp(bd, 0.35 / self.dfr, 0.35 / self.dfr) + norm_lp(bs, -0.1, 0.2) + hn_lp(s, 0.5)
              + np.sum(norm_lp(ts, self.tsr, self.tsr * 2 / 7)))
        lp += norm_lp(pp, 0, 1.0)          # when free_scale is False pp is a dummy (not used in mu)
        return lp
    def _lin(self, t, D, ts, pp):
        p0, _, br, bt, bm, ba, bd, bs = t[:8]
        return (p0 + pp * D.pilot.values + br * np.log(D.rho_s.values / pc.ref('SP0_phm')) + bt * np.log(ts / self.tsr)
                + bm * np.log(D.theta.values / self.th_ref) + ba * np.log(D.SPaq.values / pc.ref('SPaq_phm'))
                + bd * (D.DFaq.values + D.DF_shot.values - pc.ref('DFfed_centre_phm')) + bs * D.seed_ext.values / pc.range_max('seed_ext_phm'))
    def mu(self, t, D):
        pp = t[1] if self.free_scale else 0.0
        ts = D.t_shot.values.astype(float).copy()
        if len(self.miss) and len(ts) == len(self.miss_ref):
            ts[self.miss] = t[8:-1]
        ts = np.where(np.isnan(ts), self.tsr, ts)
        return self._lin(t, D, ts, pp)
    def y(self, D): return np.log(D.PDI_end.values)
    def back(self, z): return np.exp(z)
    def fit(self, D, n=20000, seed=0):
        self.miss_ref = D.batch.values
        return super().fit(D, n, seed)
    def predict(self, D, sigma=True, rng=None):
        rng = rng or np.random.default_rng(1)
        out = []
        for t in self.chain:
            ts = D.t_shot.values.astype(float).copy()
            bmap = dict(zip([n[7:] for n in self.names if n.startswith('t_shot_')], t[8:-1]))
            for i, b in enumerate(D.batch.values):
                if np.isnan(ts[i]): ts[i] = bmap.get(b, rng.normal(self.tsr, self.tsr * 2 / 7))
            ts = np.clip(ts, self.ts_floor, None)
            pp = t[1] if self.free_scale else 0.0
            m = self._lin(t, D, ts, pp)
            out.append(m + (rng.normal(size=m.shape) * t[-1] if sigma else 0))
        return np.array(out)


class LumpBlock(Block):
    """ln lump% = l0 + l_rho ln(SP0_ref/rho_s) + l_aq ln(SPaq/SPaq_ref) + l_df (DFaq + DF_shot - DF_c) + l_feed (feed_h - feed_ref)
       (pilot scale; plant units, reference levels private)"""
    name = 'lump'; names = ['l0', 'l_rho', 'l_aq', 'l_df', 'l_feed', 'sigma']
    def __init__(self):
        self.dfr = pc.ref('DFaq_phm')
        self.x0 = [np.log(0.7), 2.0, 0.5, 1.4 / self.dfr, 0.0, 0.5]
    def prior(self, t):
        l0, lr, la, ld, lf, s = t
        if SIGN and (lr < 0 or ld < 0): return -np.inf
        # l_df: N(1.4, 1.4) per DF_aq,ref; l_feed: N(0, 6) per x ref feed time
        return (norm_lp(l0, 0, 2) + norm_lp(lr, 2, 2) + norm_lp(la, 0, 2) + norm_lp(ld, 1.4 / self.dfr, 1.4 / self.dfr) + norm_lp(lf * pc.ref('feed_h'), 0, 6)
                + hn_lp(s, 1.0))
    def mu(self, t, D):
        l0, lr, la, ld, lf, s = t
        return (l0 + lr * np.log(pc.ref('SP0_phm') / D.rho_s.values) + la * np.log(D.SPaq.values / pc.ref('SPaq_phm'))
                + ld * (D.DFaq.values + D.DF_shot.values - pc.ref('DFfed_centre_phm')) + lf * (D.feed_h.values - pc.ref('feed_h')))
    def y(self, D): return np.log(D.lump_pct.values)
    def back(self, z): return np.exp(z)


class XBlock(Block):
    """X_end = 100 - u0 (SP_tot/SP_tot,ref)^(-b_I) exp(-k_c (t_cook - t_cook,ref)) - alpha * lump%
    Residual monomer falls with the total persulfate (radical concentration ~ R_i^0.5, Odian); lump% from LumpBlock at pilot
    scale, 0 at production scale."""
    name = 'X_end'; names = ['ln_u0', 'k_c', 'alpha', 'b_I', 'sigma']
    def __init__(self, lump=None):
        self.lump = lump; self.t_end = pc.t_end_min()
        self.x0 = [np.log(2.0), 3.0 / self.t_end, 0.5, 0.5, 1.0]
    def prior(self, t):
        lu, kc, al, bi, s = t
        if kc < 0 or not (0 < al < 1) or (SIGN and bi < 0): return -np.inf
        # k_c: N(6, 6) per batch time
        return norm_lp(lu, np.log(2), 1.0) + norm_lp(kc * self.t_end, 6, 6) + norm_lp(bi, 0.5, 0.25) + hn_lp(s, 2.0)
    def lump_of(self, D):
        L = D.lump_pct.values.astype(float).copy()
        if self.lump is not None:
            est = np.median(self.lump.predict(D, sigma=False), axis=0)
            L = np.where(np.isnan(L), np.exp(est), L)
        return np.where(D.pilot.values == 1, np.nan_to_num(L), 0.0)
    def mu(self, t, D):
        lu, kc, al, bi, s = t
        if not hasattr(self, '_L') or len(self._L) != len(D): self._L = self.lump_of(D)
        spt = (D.SP0.values + D.SPaq.values) / pc.ref('SPtot_phm')
        return 100 - np.exp(lu) * spt ** (-bi) * np.exp(-kc * (D.t_cook.values - t_cook_ref())) - al * self._L
    def fit(self, D, n=20000, seed=0):
        self._L = self.lump_of(D); return super().fit(D, n, seed)
    def predict(self, D, sigma=True, rng=None):
        self._L = self.lump_of(D); return super().predict(D, sigma, rng)
    def y(self, D): return D.X_end.values


class StripBlock(Block):
    """ln(Dz_final / Dz_AC) = g0 + g1 ln(Dz_AC/D_c)   (aggregation during stripping, deodorisation and concentration;
    D_c = centring diameter, private)"""
    name = 'strip'; names = ['g0', 'g1', 'sigma']; x0 = [0.1, 0.0, 0.08]
    def prior(self, t):
        g0, g1, s = t
        return norm_lp(g0, 0, 0.3) + norm_lp(g1, 0, 1) + hn_lp(s, 0.2)
    def mu(self, t, D): return t[0] + t[1] * np.log(D.Dz_AC.values / pc.size('Dz_strip_centre_nm'))
    def y(self, D):
        fin = D.Dz_FP.where(D.Dz_FP.notna(), D.Dz_DO)
        return np.log(fin.values / D.Dz_AC.values)


class ViscBlock(Block):
    """Krieger-Dougherty: ln eta = ln eta_w - [eta] phi_m ln(1 - phi_eff/phi_m),  phi_eff = phi (1 + delta/r)^3"""
    name = 'visc'; names = ['delta', 'phi_m', 'sigma']; x0 = [4.0, 0.67, 0.4]
    def prior(self, t):
        dl, pm, s = t
        if not (0 < dl < 20) or not (0.5 < pm < 0.9): return -np.inf
        return norm_lp(dl, 5, 3) + norm_lp(pm, 0.64, 0.08) + hn_lp(s, 1)
    def mu(self, t, V):
        dl, pm, s = t
        w = V.solids.values / 100; phi = w / (w + (1 - w) / 0.997 * 0.98)   # polymer density 0.98 g/cm3 (XSB)
        pe = phi * (1 + dl / (V.Dz.values / 2)) ** 3
        pe = np.minimum(pe, pm * 0.999)
        return np.log(ETA_W) - 2.5 * pm * np.log(1 - pe / pm)        # serum viscosity at 25 C, cP
    def y(self, V): return np.log(V.visc.values)
    def back(self, z): return np.exp(z)


ETA_W = 0.89            # water at 25 C (cP); QC viscosity assumed measured at 25 C
TG = dict(St=373.0, BD=188.0, AA=379.0, IA=403.0)   # K, homopolymer Tg (Polymer Handbook); chain-transfer agents excluded
MINOR = ('M3', 'M4')   # two minor functional comonomers: data column, homopolymer Tg and heat of polymerization are private


def minor_cols():
    """columns of the private data files that hold the two minor comonomers M3, M4 (private_constants.minor_comonomers)"""
    return [pc.minor_column(m) for m in MINOR]


def tg_K(k):
    """homopolymer Tg (K) of St, BD, AA, IA (Polymer Handbook) or of the minor comonomers M3, M4 (private)"""
    return TG[k] if k in TG else pc.minor_tg_K(k)


class TgBlock(Block):
    """Fox over all comonomers; unconverted monomer assigned to BD with share psi; network/crosslink offset c"""
    name = 'Tg'; names = ['c', 'psi', 'sigma']; x0 = [8.0, 0.7, 3.0]
    def prior(self, t):
        c, psi, s = t
        if not (0 <= psi <= 1): return -np.inf
        return norm_lp(c, 0, 15) + hn_lp(s, 5)
    def fox(self, D, psi):
        X = D.X_end.values / 100
        w = {k: D[k].values.astype(float) for k in ['St', 'BD', 'AA']}
        for m in MINOR: w[m] = D[pc.minor_column(m)].values.astype(float)
        w['IA'] = (D.IA0 + D.IA_late).values
        lost = (1 - X) * 100
        w['BD'] = np.maximum(w['BD'] - psi * lost, 1.0)
        w['St'] = w['St'] - (1 - psi) * lost
        tot = sum(w.values()); inv = sum(w[k] / tot / tg_K(k) for k in w)
        return 1 / inv - 273.15
    def mu(self, t, D): return self.fox(D, t[1]) + t[0]
    def y(self, D): return D.Tg.values


class PHBlock(Block):
    """discharge pH: [H+] from persulfate-derived HSO4-/SO4^2- (pKa2 1.99) + carboxyl buffer; f = released fraction"""
    name = 'pH_AC'; names = ['ln_f', 'sigma']; x0 = [np.log(0.5), 0.2]
    def prior(self, t):
        f = np.exp(t[0])
        if not (0 < f < 1): return -np.inf
        return np.log(f) + np.log(1 - f) + t[0] + hn_lp(t[1], 0.5)     # Beta(2,2) on f, Jacobian df/dln f = f
    def solve(self, D, f, eps=0.1):
        """charge balance h = s ka2/(h+ka2) + carboxylate; s = 2 f n_SP sulfate from decomposed persulfate
        (Na+ of the salt balances undecomposed S2O8 2- and one charge per sulfate); eps = carboxyl fraction in the water phase"""
        out = []
        for _, r in D.iterrows():
            mass = 100 / (r['SC_mb100'] / 100)                  # g latex per 100 g monomer
            Lw = mass * (1 - r['SC_mb100'] / 100) / 1000         # L water per 100 g monomer
            s = 2 * f * (r['SP0'] + r['SPaq']) / 238.1 / Lw     # mol/L sulfate
            AA = eps * r['AA'] / 72.06 / Lw; IA = eps * (r['IA0'] + r['IA_late']) / 130.1 / Lw
            k2, ka, i1, i2 = 10 ** -1.99, 10 ** -4.25, 10 ** -3.85, 10 ** -5.45
            def g(pH):
                h = 10 ** -pH
                return h - s * k2 / (h + k2) - AA * ka / (ka + h) - IA * (i1 * h + 2 * i1 * i2) / (h * h + i1 * h + i1 * i2)
            lo, hi = 0.0, 7.0
            for _ in range(50):
                m = 0.5 * (lo + hi)
                if g(m) > 0: lo = m
                else: hi = m
            out.append(0.5 * (lo + hi))
        return np.array(out)
    def mu(self, t, D): return self.solve(D, np.exp(t[0]))
    def y(self, D): return D.ac_pH.values

# ------------------------------------------------------------------ helpers
def summary(chain, names):
    q = np.percentile(chain, [5, 50, 95], axis=0)
    return pd.DataFrame({'param': names, 'p05': q[0], 'median': q[1], 'p95': q[2]})
