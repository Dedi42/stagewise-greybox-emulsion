"""E16: direction score of the model and of the priors alone with a replicate-based PDI threshold (0.62 = sqrt(2) x 0.44, ln units).
Input: ../out/direction_prior_pairs.csv. Output: e16_threshold_priors.json; adds P_prior, prior_sign_ok, above_replicate_threshold to sheet S5."""
import json, os, sys, pandas as pd, openpyxl
from scipy.stats import binomtest
sys.stdout.reconfigure(encoding='utf-8')
P = pd.read_csv('../out/direction_prior_pairs.csv')
P['prior_sign_ok'] = (P.P_prior > 0.5) == (P.obs_change > 0)
P['above_replicate_threshold'] = (P.property != 'PDI') | (P.obs_change.abs() >= 0.62)
S = P[P.above_replicate_threshold]; y = (S.obs_change > 0).astype(float)
out = dict(n=int(len(S)), model_correct=int(S.sign_ok.sum()), priors_correct=int(S.prior_sign_ok.sum()),
           priors_p_one_sided=binomtest(int(S.prior_sign_ok.sum()), len(S), 0.5, alternative='greater').pvalue,
           priors_brier=float(((S.P_prior - y) ** 2).mean()), priors_correct_all16=int(P.prior_sign_ok.sum()))
json.dump(out, open('e16_threshold_priors.json', 'w'), indent=1); print(out)
f = os.environ.get('SUPP_TABLES_XLSX', 'Supplementary_Tables.xlsx'); wb = openpyxl.load_workbook(f); ws = wb['S5_directional_pairs']
hdr = [c.value for c in ws[1]]; key = {(r.pair, r.property): r for r in P.itertuples()}
for name in ['P_prior', 'prior_sign_ok', 'above_replicate_threshold']:
    col = hdr.index(name) + 1 if name in hdr else len(hdr) + 1
    if name not in hdr: hdr.append(name); ws.cell(1, col, name)
    for i in range(2, ws.max_row + 1):
        k = (ws.cell(i, 1).value, ws.cell(i, 2).value); r = key.get(k)
        v = None if r is None else getattr(r, name)
        ws.cell(i, col, None if v is None else (round(float(v), 3) if name == 'P_prior' else bool(v)))
wb.save(f); print('S5 updated', sum(1 for k in key if k))
