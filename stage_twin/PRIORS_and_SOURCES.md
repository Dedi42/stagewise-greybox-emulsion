# Stage-wise grey-box model: priors, fixed constants and their sources

`stage_twin` is the code name of the stage-wise grey-box model.

All DOIs checked against Crossref on 2026-11-29. Plant data stay confidential. Levers are stated as ratios to the reference recipe (× ref), fractions of the plant range or ΔT from the reference seed temperature; the code converts them with `private_constants.py`.

## Fixed physical constants

| Quantity | Value | Source |
|---|---|---|
| Persulfate decomposition activation energy | E_a = 140 kJ/mol. Used only for the ratio k_d(T)/k_d(T_ref). | Kolthoff & Miller, JACS 1951, 73, 3055, doi:10.1021/ja01151a024 |
| HSO4⁻ pKa2 | 1.99 | WATEQ4F database, 1.988 at 25 °C (Ball & Nordstrom 1991, USGS Open-File Report 90-129, doi:10.3133/ofr90129) |
| Acrylic acid pKa | 4.25 | 4.247 at 25 °C, "Reliable" (Serjeant & Dempsey 1979, IUPAC compilation; IUPAC Digitized pKa Dataset v2.4a entry serjeant2135, doi:10.5281/zenodo.7236452) |
| Itaconic acid pKa1 / pKa2 | 3.85 / 5.45 | value used; IUPAC values 3.63/5.00 (I → 0) and 3.68/5.14 (I = 0.1) at 25 °C (entry serjeant2550) change predicted discharge pH by ≤ 0.003 at the posterior f and ≤ 0.03 with f refitted (SI Table S2b) |
| Homopolymer Tg, K | PS 373, emulsion PBD 188, PAA 379, P(IA) 403; two minor functional comonomers (Tg from the Polymer Handbook; private) | Polymer Handbook, 4th ed. (Brandrup, Immergut, Grulke, Wiley 1999). The P(IA) value is approximate; minor comonomers together are < 2 wt %. |
| Mixing time | θ95 = 5.2 / (N Np^(1/3)) · (T/D)². Np from the plant power curves (confidential; private constants). Vessel and impeller diameters are also confidential (private constants). | Grenville & Nienow, Handbook of Industrial Mixing, Wiley 2003, ch. 9, doi:10.1002/0471451452.ch9 |
| Water viscosity | 0.89 mPa·s (water, 25 °C; code ETA_W). Krieger–Dougherty with [η] = 2.5. | Krieger & Dougherty, Trans. Soc. Rheol. 1959, 3, 137, doi:10.1122/1.548848 |

## Priors, mean ± SD, with physical basis

| Block | Parameter | Prior | Basis |
|---|---|---|---|
| Dz | a (N_p ∝ ρ^a) | N(0.4, 0.1) | Smith & Ewart, J. Chem. Phys. 1948, 16, 592, doi:10.1063/1.1746951 |
| Dz | b (N_p ∝ S^b) | fixed at 0.6 | same source (S0 is nearly constant in the data) |
| Dz | d_s (external seed diameter) | lognormal, median 40 nm, SD 0.3 | typical seed latex; enters the exact particle-count ratio of the external seed |
| Dz | k_KCl, pilot offset | N(0, 0.32) per KCl plant range, N(0, 0.2) | electrolyte effect on N_p of unknown sign; DLS operator / scale |
| PDI | p0 (intercept, ln PDI) | N(ln(0.8 PDI_spec), 1) | weak; centred below the specification |
| PDI | b_ρ (seed radical flux) | N(−1.2, 0.4), ≤ 0 | Smith–Ewart upper-bound limit: τ ∝ ρ^(−0.6); PDI ∝ τ² ∝ ρ^(−1.2) (earlier −0.8 mistook the particle-number exponent for the time exponent) |
| PDI | b_t (seed-shot duration) | N(1.0, 0.5), ≥ 0 | nucleation lasts as long as monomer is delivered; the bound PDI ∝ t_shot² gives 2 |
| PDI | b_mix (blend time) | N(0.5, 0.5), ≥ 0 | local monomer/initiator excess at poorer mixing broadens nucleation |
| PDI | b_aq (fed initiator) | N(0.5, 0.5), ≥ 0 | homogeneous secondary nucleation by water-phase radicals: Hansen & Ugelstad, J. Polym. Sci. Polym. Chem. 1978, 16, 1953, doi:10.1002/pol.1978.170160814 |
| PDI | b_df (late emulsifier) | N(0.35, 0.35) per DF_aq,ref, ≥ 0 | micellar secondary nucleation when the fed emulsifier exceeds surface coverage |
| PDI | b_seed (external seed) | N(−0.1, 0.2) per seed plant range, ≤ 0 | pre-formed particles capture radicals and suppress new nucleation |
| PDI | missing t_shot (B6, B12) | N(1, 0.29) × t_shot,ref | distribution of the logged seed shots (0.57–1.36 × ref) |
| Lump | l_ρ; l_df; l_feed | N(2, 2); N(1.4, 1.4) per DF_aq,ref; N(0, 6) per × ref feed time; l_ρ, l_df ≥ 0 | radical deficit means fewer seed particles and monomer accumulation; excess emulsifier destabilizes |
| X | u0, k_c, α | lognormal(ln 2, 1); N(6, 6) per batch time; U(0, 1) | cook-out decay of the residual monomer; α is the solids fraction of the wet lumps removed before the gravimetric conversion |
| X | ν (b_I) | N(0.5, 0.25), ≥ 0 | total-SP exponent of residual monomer (Odian 2004) |
| Tg | c, ψ | N(0, 15) K; U(0, 1) | network/cross-link offset: Fox & Loshaek, J. Polym. Sci. 1955, 15, 371, doi:10.1002/pol.1955.120158006. ψ is the BD share of the unconverted monomer. |
| Viscosity | δ, φ_m | N(5, 3) nm; N(0.64, 0.08) | hydrated carboxyl layer; φ_m rises with polydispersity: Farris, Trans. Soc. Rheol. 1968, 12, 281, doi:10.1122/1.549109 |
| pH | f = ξ (fraction of charged persulfate decomposed by discharge; released acid) | Beta(2, 2) (as coded in stage_twin.PHBlock) | partial persulfate decomposition (Kolthoff & Miller) |
| all | σ (residual) | half-normal | batch-to-batch scatter, which includes the DLS replicate scatter |

## Statistical method

- **Adaptive Metropolis:** Haario, Saksman & Tamminen, Bernoulli 2001, 7, 223, doi:10.2307/3318737.
- **Modular ("cut") calibration, block by block:** Liu, Bayarri & Berger, Bayesian Analysis 2009, 4, 119, doi:10.1214/09-BA404.
- **Bayesian calibration with discrepancy (context):** Kennedy & O'Hagan, JRSS B 2001, 63, 425, doi:10.1111/1467-9868.00294.
- **DLS cumulants:** Koppel 1972, doi:10.1063/1.1678153; ISO 22412:2025.
