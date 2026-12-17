"""Scale-up, stability and heat checks (no new plant data). Vessel geometry, seed-stage settings, reference recipe and mass-balance
amounts are confidential and read from private_constants.py (config/private_constants.json, data/recipe_constants.json).
The SI reports the dimensionless descriptors and production/pilot ratios (Tables S18c, S18d).
Output: out/scaleup_table.csv (dimensionless descriptors per scale; dimensional quantities incl. Re and P/V only as
production/pilot ratios), out/seed_checks.json (normalized)"""
import json, numpy as np, pandas as pd
import stage_twin as st, private_constants as pc
OUT = st.HERE + '/out/'
RHO, MU = 1000.0, pc.mu_water_seed()  # water density (kg m-3) and viscosity at the seed stage (Pa s, private constant)
NU = MU / RHO
KH = 3.45                               # L mol-1, acid-catalysed persulfate loss (refitted earlier PBE model)
G = {sc: dict(pc.geometry(sc)) for sc in ('pilot', 'prod')}


def wetted_area(T, V):                  # flat-bottom cylinder, wall + bottom
    H = V / (np.pi * T ** 2 / 4)
    return np.pi * T * H + np.pi * T ** 2 / 4, H


rows = []
for sc, g in G.items():
    N = g['rpm_seed'] / 60.0; Dm, Tv, V0, V1 = g['impeller_D_m'], g['vessel_T_m'], g['V_seed_m3'], g['V_full_m3']
    P = g['Po'] * RHO * N ** 3 * Dm ** 5
    eps = P / (RHO * V0)
    A0, H0 = wetted_area(Tv, V0); A1, H1 = wetted_area(Tv, V1)
    th = st.theta_mix(sc, g['rpm_seed'])
    rows.append({'scale': sc, 'impeller D (m)': Dm, 'vessel T (m)': Tv, 'D/T': Dm / Tv, 'Po': g['Po'],
                 'seed-stage agitation (rpm)': g['rpm_seed'], 'seed-stage volume (m3)': V0, 'fill fraction (seed)': V0 / V1,
                 'liquid height / T (seed)': H0 / Tv, 'tip speed (m/s)': np.pi * N * Dm, 'Re': RHO * N * Dm ** 2 / MU,
                 'P/V seed (W/m3)': P / V0, 'Kolmogorov scale (um)': (NU ** 3 / eps) ** 0.25 * 1e6, 'blend time theta95 (s)': th,
                 'seed shot / blend time': g['t_shot_min'] * 60 / th, 'A/V seed (1/m)': A0 / V0, 'A/V full (1/m)': A1 / V1,
                 'discharge pH': g['discharge_pH'], 'radical yield 1/(1+kH[H+])': 1 / (1 + KH * 10 ** -g['discharge_pH'])})
T = pd.DataFrame(rows).set_index('scale').T
T['prod / pilot'] = T['prod'].astype(float) / T['pilot'].astype(float)
# public table: dimensionless descriptors per scale, dimensional quantities (lengths, volumes, speeds, Re, power per volume, eddy
# scale, blend time, A/V) ONLY as production/pilot ratios - no absolute power, Reynolds number or vessel size is written
DIMENSIONAL = ['impeller D (m)', 'vessel T (m)', 'seed-stage agitation (rpm)', 'seed-stage volume (m3)', 'tip speed (m/s)', 'Re',
               'P/V seed (W/m3)', 'Kolmogorov scale (um)', 'blend time theta95 (s)', 'A/V seed (1/m)', 'A/V full (1/m)', 'discharge pH']
eps_ratio = float(T.loc['P/V seed (W/m3)', 'prod / pilot'])
yld = float(T.loc['radical yield 1/(1+kH[H+])', 'prod / pilot'])
T = T.astype(float); T.loc[DIMENSIONAL + ['radical yield 1/(1+kH[H+])'], ['pilot', 'prod']] = np.nan   # yield per scale would give the pH
T = T.rename(index=lambda r: r.split(' (')[0] if r in DIMENSIONAL else r)
T.to_csv(OUT + 'scaleup_table.csv')
pd.set_option('display.width', 200); print(T.round(3).to_string())

# relative maximum stable droplet size (Hinze, d_max ~ eps^-0.4) and PDI shift from the radical-yield difference
post = pd.read_csv(OUT + 'post_PDI.csv'); b_rho = post['b_rho'].median() if 'b_rho' in post else -1.07   # as run for Table S18d: -1.07

# ---- seed stage of the confirmation recipe: ionic strength, Debye length, surface, heat
_C = pc.recipe_constants()                                    # proprietary, not distributed
mon = _C['shot_monomers_phm']                                 # non-BD monomers of the shot feed
dH = dict(St=69.873 / 104.15, AA=77.5 / 72.06)                 # MJ/kg (earlier PBE model; Brandrup for AA)
for _m in st.MINOR: dH[pc.minor_column(_m)] = pc.minor_dH_MJ_per_kg(_m)   # minor comonomers M3, M4 (private; Brandrup)
shot = _C['shot_fraction'] * sum(mon.values())                # monomer in the seed shot
dHmix = sum(mon[k] * dH[k] for k in mon) / sum(mon.values())  # MJ/kg
water0, charge0 = _C['water0_phm'], _C['charge0_phm']         # water in the initial charge; initial charge
dT_ad = shot * dHmix * 1000 / (charge0 * 4.18)                 # K, whole shot polymerized at once in the initial charge


def ionic(SP0, KCl=0.0):
    c_sp = SP0 / 238.1 / (water0 / 1000)        # mol per kg water (Na2S2O8)
    c_k = KCl / 74.55 / (water0 / 1000)
    I = 3 * c_sp + c_k
    return I, 0.304 / np.sqrt(I)


def ionic_rel(sp0_rel, kcl_frac=0.0):
    """ionic strength and Debye length relative to the present recipe (SP0 = 1 x ref, no KCl)"""
    I0, k0 = ionic(pc.ref('SP0_phm'))
    I, k = ionic(sp0_rel * pc.ref('SP0_phm'), kcl_frac * pc.range_max('KCl_phm'))
    return round(I / I0, 3), round(k / k0, 3)


seedT = {b: max(v) for b, v in st.seed_dt().items()}             # K above T_ref
tsr = pc.ref('t_shot_min')
chk = {'P_V_ratio_seed_prod_over_pilot': eps_ratio, 'Hinze_dmax_ratio_prod_over_pilot': eps_ratio ** -0.4,
       'radical_yield_ratio_prod_over_pilot': yld, 'PDI_factor_from_yield (rho^b_rho)': yld ** b_rho,
       'dH_shot_MJ_per_kg': dHmix, 'dT_adiabatic_whole_shot_K': dT_ad,
       'heat_rate_if_polymerized_as_fed_rel_to_reference_shot': {'shot 0.57 x ref': 1 / (4 / 7), 'shot 1.00 x ref': 1.0},
       'max_seed_stage_excursion_above_T_ref_K': seedT,
       'ionic_strength_and_debye_length_rel_to_present': {'present SP0 1.00 x ref': ionic_rel(1.0), 'confirmation SP0 1.33 x ref': ionic_rel(4 / 3),
                                                         'B7 SP0 1.00 x ref + KCl 1.00 of range': ionic_rel(1.0, 1.0),
                                                         'B8 SP0 1.00 x ref + KCl 0.50 of range': ionic_rel(1.0, 0.5)},
       'surface_area_factor_SP0_1.33_vs_1.00_x_ref (Np^(1/3), a=0.37)': (4 / 3) ** (0.37 / 3)}
json.dump(chk, open(OUT + 'seed_checks.json', 'w'), indent=1); print(json.dumps(chk, indent=1))
