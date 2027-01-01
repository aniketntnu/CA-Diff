"""Merge sets_fid.json + sets_piq.json into SUMMARY.md (same columns as 20261015_iqa_cvl/SUMMARY.md). usage: python summary_new.py [--smoke]"""
import os, sys, json
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/../20261017_grrnn_cvl_newrun')
import cvl_sets_new as cs
SMOKE = '--smoke' in sys.argv; OUT = f'{HERE}/smoke' if SMOKE else HERE
F = json.load(open(f'{OUT}/sets_fid.json', encoding='utf-8')); P = json.load(open(f'{OUT}/sets_piq.json', encoding='utf-8'))
notes = json.load(open(f'{OUT}/sets_notes.json', encoding='utf-8')) if os.path.exists(f'{OUT}/sets_notes.json') else cs.load(500 if SMOKE else 0)['notes']
json.dump(notes, open(f'{OUT}/sets_notes.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False)
HDR = '| set | crops | FID ↓ | KID×10³ ↓ | HWD ↓ | LPIPS ↓ | DISTS ↓ | HaarPSI ↑ | MDSI ↓ | FSIM ↑ | GMSD ↓ | VSI ↑ | BRISQUE ↓ |\n|---|---|---|---|---|---|---|---|---|---|---|---|---|'
PK = ['lpips', 'dists', 'haarpsi', 'mdsi', 'fsim', 'gmsd', 'vsi']
def fmt(v, d): return '–' if v is None else f'{v:.{d}f}'
def cells(f, p): return [fmt(f.get('fid'), 2), fmt(None if f.get('kid') is None else 1000 * f['kid'], 2), fmt(f.get('hwd'), 3)] + [fmt(p.get(k), 4) for k in PK] + [fmt(p.get('brisque'), 2)]
def row(label, f, p):
    n = f.get('n', p.get('n', 0))
    return f'| {label} | {n:,} | ' + (' | '.join(cells(f, p)) if n >= 2 else '– | – | – | – | – | – | – | – | – | – | –') + ' |'
FW = {'ws': 'WS-CVL', 'od': 'OD-CVL (One-DM)'}
L = ['# Image-quality table, NEW CVL correction run (2026-10-16 runs; measured 2026-10-17' + (', SMOKE 500 ids per set' if SMOKE else '') + ')', '',
     'Reference for every generated crop = the REAL CVL crop of the same id (`allData/CVL/allCrops_preprocess/<id>.png`). ALL images, real and',
     'generated, are converted to GRAYSCALE (PIL `convert("L")`) before any metric. Protocol identical to `20261015_iqa_cvl` (FID / KID / HWD: HWD package,',
     '"whole image" protocol of `style_metrics/style_metrics.py`, word -> 299x299 Inception, KID 100 subsets <= 1000 seed 0, HWD = VGG16 font-square height 64,',
     'official per-writer centroid distance; piq 0.8.0: 64x256 white canvas, height 64, width capped at 256, gray x3). Per-image piq values: `per_image.tsv`;',
     'raw numbers: `sets_fid.json`, `sets_piq.json`; set notes + asserted counts: `sets_notes.json`.',
     'Lower-is-better FID/KID/HWD/LPIPS/DISTS/MDSI/GMSD/BRISQUE; higher-is-better HaarPSI/FSIM/VSI. Pairwise metrics have no real-vs-real floor (identical pairs).', '',
     'Runs: main `20261016_cvl_fullrun_new/{ws,od}` + local-CCG `20261016_cvl_localccg_new/{ws,od}` (11_ccgloc, 12_fusedloc). '
     f'WS-CVL {notes["ws"]["rows"]:,} ids; OD-CVL {notes["od"]["rows"]:,} ids (3 GT crops without a CVL64 image are absent from the One-DM run: {", ".join(notes["od"]["ids_missing_from_run"])}).',
     'Set of a method = baseline OCR-correct crops + the crops the method corrected (Table-3 "all set"; [n corrected] in the label); "gated" = operator runs only on baseline-wrong words.',
     'Union current = fused > style > ccg; union ccg-first = ccg > ccg_loc > style > fused > fused_loc. All set counts equal the aggregator `09_summary/SUMMARY.txt` counts (asserted).', '',
     '### Real-vs-real floor and generated baselines', '', HDR]
fl = F['real/half_A_vs_half_B']
L.append(f"| real CVL half A vs half B (writer-stratified, {fl['n_a']:,} vs {fl['n_b']:,}) | {fl['n_a']:,} | {fl['fid']:.2f} | {1000 * fl['kid']:.2f} | {fl['hwd']:.3f} | – | – | – | – | – | – | – | – |")
for fw in ('ws', 'od'):
    for k, kl in [('all', 'all'), ('ok', 'OCR-correct'), ('wrong', 'OCR-wrong')]: L.append(row(f'{FW[fw]} generated baseline, {kl}', F.get(f'{fw}/{k}', {}), P.get(f'{fw}/{k}', {})))
for fw in ('ws', 'od'):
    nt = notes[fw]
    L += ['', f'### {FW[fw]} correction run: {nt["rows"]:,} ids, baseline correct {nt["baseline_correct"]:,} / wrong {nt["baseline_wrong"]:,}; rows = base-correct + corrected', '', HDR]
    L.append(row('baseline (OCR-correct baseline crops)', F.get(f'{fw}/ok', {}), P.get(f'{fw}/ok', {})))
    L.append(row('baseline OCR-wrong crops (not in any set below)', F.get(f'{fw}/wrong', {}), P.get(f'{fw}/wrong', {})))
    for m in cs.METHODS + list(cs.UNIONS):
        f = F.get(f'{fw}/{m}', {}); p = P.get(f'{fw}/{m}', {}); nc = p.get('corrected_only', {}).get('n', 0)
        L.append(row(f'{cs.LABEL[m]} [{nc:,} corrected]', f, p))
    L += ['', 'Corrected crops only (the bracketed subsets):', '', HDR]
    for m in cs.METHODS + list(cs.UNIONS):
        f = F.get(f'{fw}/{m}', {}).get('corrected_only', {}); p = P.get(f'{fw}/{m}', {}).get('corrected_only', {})
        L.append(row(cs.LABEL[m], f, p))
open(f'{OUT}/SUMMARY.md', 'w', encoding='utf-8').write('\n'.join(L) + '\n'); print('\n'.join(L))
