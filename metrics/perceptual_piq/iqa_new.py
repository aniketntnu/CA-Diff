"""
piq full-reference metrics for the NEW CVL correction run — protocol = 20261015_iqa_cvl/iqa_cvl.py (unchanged):
generated crop vs the REAL CVL crop of the same id; both GRAYSCALE (PIL convert('L')), resized to height 64 (aspect kept),
width capped at 256, pasted left on a white 64x256 canvas, 3 channels, [0,1]. piq 0.8.0: LPIPS(vgg), DISTS, HaarPSI, MDSI, FSIM,
GMSD, VSI (pairs) and BRISQUE (no-reference, generated only). Per-image values in per_image.tsv; set value = mean over the set.
Sets: ../20261017_grrnn_cvl_newrun/cvl_sets_new.py. usage: python iqa_new.py [--smoke]   (--smoke = 500 ids per set)
"""
import os, sys, json
import numpy as np, torch, piq
from PIL import Image
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, f'{HERE}/../20261017_grrnn_cvl_newrun')
import cvl_sets_new as cs
SMOKE = '--smoke' in sys.argv; OUT = f'{HERE}/smoke' if SMOKE else HERE; os.makedirs(OUT, exist_ok=True)
D = cs.load(500 if SMOKE else 0); items = D['items']; real = D['real']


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
        except Exception:
            for j, k in enumerate(idx):
                try: V['brisque'][k] = float(piq.brisque(x[j:j + 1], data_range=1.))
                except Exception: pass
        if b % 50 == 0: print(f'[iqa new] {b * 256}/{len(items)}', flush=True)
with open(f'{OUT}/per_image.tsv', 'w', encoding='utf-8') as f:
    f.write('source\timage\t' + '\t'.join(K) + '\n')
    for k, (src, i, _) in enumerate(items): f.write(f'{src}\t{i}\t' + '\t'.join(f'{V[m][k]:.6f}' for m in K) + '\n')
R = {}
def stats(ix): ix = np.array(ix, int); return dict(n=int(len(ix)), **{k: float(np.nanmean(V[k][ix])) if len(ix) else None for k in K}, brisque_nan=int(np.isnan(V['brisque'][ix]).sum()))
for fw, S in D['groups'].items():
    for name, ix in S.items():
        if name in ('all', 'ok', 'wrong'): R[f'{fw}/{name}'] = stats(ix)
        else: R[f'{fw}/{name}'] = dict(stats(S['ok'] + ix), corrected_only=stats(ix))      # Table-3 "all set" = base-correct + corrected
json.dump(R, open(f'{OUT}/sets_piq.json', 'w', encoding='utf-8'), indent=1, ensure_ascii=False); print(json.dumps(R, indent=1)); print('DONE piq')
