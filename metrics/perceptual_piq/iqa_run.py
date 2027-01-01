"""
Full-reference image-quality metrics between each generated crop and the REAL IAM crop of the same word id, on exactly the
crop sets of the GR-RNN / writer tables: baseline = baseline crops our OCR reads correctly; <method> = those + the method's
corrected crops; unions (current: fused > style > ccg; ccg first: ccg > ccg_loc > style > fused > fused_loc).
Metrics (piq 0.8.0): LPIPS(vgg), DISTS, HaarPSI, MDSI, FSIM, GMSD, VSI (pairs) and BRISQUE (no-reference, generated only).
Both images: grayscale, resized to height 64 (aspect kept), width capped at 256, pasted left on a white 64x256 canvas, 3 channels, [0,1].
Real crop = the image_path of the writer-classifier lists (same real crops as HWD/FID in Table 3). Per-image values are saved;
set value = mean over the set. usage: python iqa_run.py <fw>
"""
import os, sys, csv, glob, json
import numpy as np, torch, piq
from PIL import Image
fw = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__))
E = '/cluster/datastore/aniketag/word_error_correction_experiments'; WI = '/cluster/datastore/aniketag/word_error_correction_repo/writer_identification'
ROOT = {'ws': f'{E}/20260927_fullrun_v2/ws', 'dp': f'{E}/20261013_dp_fullrun_maxpool/dp', 'od': f'{E}/20260927_fullrun_v2/od'}[fw]
LOC = {'ws': f'{E}/20261001_localccg_full/ws', 'dp': f'{E}/20261013_dp_localccg_maxpool/dp', 'od': f'{E}/20261001_localccg_full/od'}[fw]
MD = {'apg': (ROOT, '07_apg'), 'dog': (ROOT, '06_dog'), 'ccg': (ROOT, '04_ccg'), 'ccg_apg': (ROOT, '08_ccgapg'), 'style': (ROOT, '03_style'),
      'fused': (ROOT, '05_fused'), 'ccg_loc': (LOC, '11_ccgloc'), 'fused_loc': (LOC, '12_fusedloc')}
H = ['image', 'gt', 'ocr_base', 'ok', 'ocr_final', 'n_tries', 'final_letters', 'final_w', 'attempted']
def rd(root, pat):
    d = {}
    for f in sorted(glob.glob(f'{root}/{pat}')):
        fh = open(f); first = fh.readline(); fh.seek(0); fn = None if first.startswith('image\t') else H
        for r in csv.DictReader(fh, fieldnames=fn, delimiter='\t', quoting=csv.QUOTE_NONE): d[r['image']] = r
    return d
real = {}
for s in ['train', 'val']:
    for r in csv.DictReader(open(f'{WI}/lists/{fw}_{s}.csv')): real[r['line_id']] = r['image_path']
base = rd(ROOT, '01_baseline/baseline_rows.shard*.tsv'); fin = {m: rd(r, d + '/final_rows.shard*.tsv') for m, (r, d) in MD.items()}
wrong = [i for i, r in base.items() if r['base_ok'] == '0']; bc = [i for i, r in base.items() if r['base_ok'] == '1']
items = [('baseline', i, f'{ROOT}/01_baseline/images/{i}.png') for i in bc]
FX = {}
for m, (r, d) in MD.items():
    FX[m] = [i for i in wrong if i in fin[m] and fin[m][i]['ok'] == '1']; items += [(m, i, f'{r}/{d}/images/{i}.png') for i in FX[m]]


def canvas(p):
    im = Image.open(p).convert('L'); w, h = im.size; nw = max(1, min(256, round(w * 64 / h)))
    im = im.resize((nw, 64), Image.BILINEAR); c = Image.new('L', (256, 64), 255); c.paste(im, (0, 0))
    return torch.from_numpy(np.asarray(c, dtype=np.float32) / 255.0)[None].repeat(3, 1, 1)


class DS(torch.utils.data.Dataset):
    def __len__(s): return len(items)
    def __getitem__(s, k): src, i, p = items[k]; return canvas(p), canvas(real[i]), k


dev = torch.device('cuda'); lp = piq.LPIPS(reduction='none').to(dev); ds = piq.DISTS(reduction='none').to(dev)
K = ['lpips', 'dists', 'haarpsi', 'mdsi', 'fsim', 'gmsd', 'vsi', 'brisque']; V = {k: np.full(len(items), np.nan) for k in K}
dl = torch.utils.data.DataLoader(DS(), batch_size=256, shuffle=False, num_workers=8, pin_memory=True)
with torch.no_grad():
    for b, (x, y, idx) in enumerate(dl):
        x, y = x.to(dev), y.to(dev); idx = idx.numpy()
        V['lpips'][idx] = lp(x, y).flatten().cpu().numpy(); V['dists'][idx] = ds(x, y).flatten().cpu().numpy()
        V['haarpsi'][idx] = piq.haarpsi(x, y, data_range=1., reduction='none').cpu().numpy()
        V['mdsi'][idx] = piq.mdsi(x, y, data_range=1., reduction='none').cpu().numpy()
        V['fsim'][idx] = piq.fsim(x, y, data_range=1., reduction='none').cpu().numpy()
        V['gmsd'][idx] = piq.gmsd(x, y, data_range=1., reduction='none').cpu().numpy()
        V['vsi'][idx] = piq.vsi(x, y, data_range=1., reduction='none').cpu().numpy()
        try: V['brisque'][idx] = piq.brisque(x, data_range=1., reduction='none').cpu().numpy()
        except Exception as e:
            for j, k in enumerate(idx):
                try: V['brisque'][k] = float(piq.brisque(x[j:j + 1], data_range=1.))
                except Exception: pass
        if b % 20 == 0: print(f'[{fw}] {b * 256}/{len(items)}', flush=True)
with open(f'{HERE}/per_image_{fw}.tsv', 'w') as f:
    f.write('source\timage\t' + '\t'.join(K) + '\n')
    for k, (src, i, _) in enumerate(items): f.write(f'{src}\t{i}\t' + '\t'.join(f'{V[m][k]:.6f}' for m in K) + '\n')
key = {(src, i): k for k, (src, i, _) in enumerate(items)}
def union(order):
    pick = {}
    for m in order:
        for i in FX[m]:
            if i not in pick: pick[i] = m
    return list(pick.items())
SETS = {'baseline': []}
for m in ['apg', 'dog', 'ccg', 'ccg_apg', 'ccg_loc', 'style', 'fused', 'fused_loc']: SETS[m] = [(i, m) for i in FX[m]]
SETS['union, current'] = union(['fused', 'style', 'ccg']); SETS['union, ccg first'] = union(['ccg', 'ccg_loc', 'style', 'fused', 'fused_loc'])
bidx = [key[('baseline', i)] for i in bc]; R = {}
for name, corr in SETS.items():
    ix = np.array(bidx + [key[(m, i)] for i, m in corr])
    R[name] = dict(n=int(len(ix)), **{k: float(np.nanmean(V[k][ix])) for k in K}, brisque_nan=int(np.isnan(V['brisque'][ix]).sum()))
json.dump(R, open(f'{HERE}/sets_{fw}.json', 'w'), indent=1); print(json.dumps(R, indent=1))
