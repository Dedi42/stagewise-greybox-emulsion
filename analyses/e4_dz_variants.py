"""E4 (additional analysis): structural variants of the D_z submodel (M1), nested LOBO (each fold refits MCMC)
plus strict blind test on B13-B18 (B12 recipe, logged shot time and seed temperature; fitted on 14 batches).
 V0 frozen form (Smith-Ewart a ~ N(0.4,0.1), emulsifier exponent 0.6 fixed)
 V1 coagulative nucleation: weak initiator dependence a ~ N(0.2,0.1) (Feeney/Napper/Gilbert coagulative theory)
 V2 V0 + seed-shot time term g ln(t_shot/t_shot,ref), g ~ N(0,0.1) (shot time sets how long nucleation lasts)
 V3 V0 + secondary nucleation by fed initiator e ln(SPaq/SPaq,ref), e ~ N(0,0.1)
 V5 V0 with KCl constrained to lower the particle number (k_KCl <= 0, half-normal 0.5)
 V6 V5 + shot-time term, x ~ N(0, 0.3)
 V7 V0 with the seed-radical exponent free in sign, a ~ N(0, 0.3) (data decide; tests a temperature-driven coagulation reading)
 V4 V0 with separate scatter for pilot and production (heteroscedastic sigma)
Usage: python e4_dz_variants.py [NIT] [V0,V1,...] [output file name]. Output: analyses/out/e4_dz_variants.csv
(MAPE and Spearman are relative; k_KCl is reported per KCl plant range)."""
import numpy as np, pandas as pd, sys, zlib
from scipy.stats import spearmanr
from common_analyses import RES, st, pc, external_frame, dT_logged
NIT = int(sys.argv[1]) if len(sys.argv) > 1 else 20000
TREF, SPAQ_REF = pc.ref('t_shot_min'), pc.ref('SPaq_phm')
D, _ = st.load(); D['t_sh'] = D.t_shot.fillna(TREF)
class V(st.DzBlock):
    def __init__(s, kind): s.kind = kind; s.names = ['d0','d_pilot','a_SE','k_KCl','ln_ds','x','sigma','sig2']; s.x0 = [np.log(pc.size('Dz_ref_nm')),0,0.4,-0.05,np.log(40),0,0.06,0.06]
    def prior(s, t):
        d0, dp, a, kk, lds, x, sg, sg2 = t
        am = 0.2 if s.kind == 'V1' else 0.0 if s.kind == 'V7' else 0.4
        asd = 0.3 if s.kind == 'V7' else 0.1
        p = st.norm_lp(dp,0,0.2)+st.norm_lp(a,am,asd)+(st.hn_lp(-kk,0.5) if s.kind in ('V5','V6') else st.norm_lp(kk,0,0.3))+st.norm_lp(lds,np.log(40),0.3)+st.hn_lp(sg,0.1)
        p += st.norm_lp(x,0,0.3) if s.kind == 'V6' else st.norm_lp(x,0,0.1) if s.kind in ('V2','V3') else st.norm_lp(x,0,0.001)
        p += st.hn_lp(sg2,0.1) if s.kind == 'V4' else st.norm_lp(sg2,0.06,0.001)
        return p
    def mu(s, t, D):
        d0, dp, a, kk, lds, x, sg, sg2 = t
        base = st.DzBlock.mu(s, [d0, dp, a, kk, lds, sg], D)
        if s.kind in ('V2','V6'): base = base - x * np.log(D.t_sh.values / TREF) / 3
        if s.kind == 'V3': base = base - x * np.log(D.SPaq.values / SPAQ_REF) / 3
        return base
    def loglik(s, t, D):
        y = s.y(D); m = s.mu(t, D); sg = np.where(D.pilot.values == 1, t[6], t[7] if s.kind == 'V4' else t[6])
        if np.any(sg <= 0): return -np.inf
        ok = np.isfinite(y); r = (y[ok]-m[ok])/sg[ok]; return float(np.sum(-0.5*r*r-np.log(sg[ok])))
    def predict(s, D, rng=None):
        rng = rng or np.random.default_rng(1); M = np.array([s.mu(t, D) for t in s.chain])
        sg = np.where(D.pilot.values[None,:] == 1, s.chain[:, 6:7], s.chain[:, 7:8] if s.kind == 'V4' else s.chain[:, 6:7])
        return M + rng.normal(size=M.shape) * sg
# blind rows
E = external_frame(); B12 = D[D.batch == 'B12']
N = pd.concat([B12] * 6, ignore_index=True); N['batch'] = E.B.values
N['t_sh'] = E.t_shot_logged.fillna(TREF).values
N['kd_seed'] = [st.kd_ratio(dT) if np.isfinite(dT) else 1.0 for dT in dT_logged(E.T_mean20_logged.values)]; N['rho_s'] = N.SP0 * N.kd_seed
yN = E.Dz.values
rows = []
KINDS = sys.argv[2].split(',') if len(sys.argv) > 2 else ['V0','V1','V2','V3','V4','V5','V6']
OUTF = sys.argv[3] if len(sys.argv) > 3 else 'e4_dz_variants.csv'
for kind in KINDS:
    L = []
    for b in D.batch:
        tr = D[D.batch != b].reset_index(drop=True); te = D[D.batch == b].reset_index(drop=True)
        blk = V(kind).fit(tr, n=NIT, seed=zlib.crc32(str(b).encode()) % 1000)
        L.append(np.exp(np.median(blk.predict(te)[:, 0])))
    L = np.array(L); y = D.Dz_end.values; prod = D.pilot.values == 0
    full = V(kind).fit(D, n=NIT, seed=0); pb = np.exp(np.median(full.predict(N), axis=0))
    r = dict(variant=kind, LOBO_MAPE_all=100*np.mean(abs(L/y-1)), LOBO_MAPE_prod=100*np.mean(abs(L[prod]/y[prod]-1)),
             spearman_prod=spearmanr(y[prod], L[prod])[0], blind_MAPE_B13_B18=100*np.mean(abs(pb/yN-1)),
             post_x_median=float(np.median(full.chain[:, 5])), post_a_median=float(np.median(full.chain[:, 2])),
             post_kKCl_per_range_median=float(np.median(full.chain[:, 3])) * pc.range_max('KCl_phm'))
    print(r, flush=True); rows.append(r)
pd.DataFrame(rows).to_csv(RES / OUTF, index=False)
