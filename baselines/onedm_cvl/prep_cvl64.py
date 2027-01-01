"""Build One-DM-format CVL data (CVL64-new / CVL64_laplace / CVL64_{train,test}.txt).

Reproduces the format of One-DM's released IAM64 data (verified on the release, see README):
  * image  : grayscale stored as 3 equal channels, height 64, width = 32 * len(label)  (8,861/8,862 sampled IAM64 files obey this)
  * laplace: 1-channel uint8 {0,255}; positive response of the 4-neighbour Laplacian kernel
             [[0,1,0],[1,-4,1],[0,1,0]] (zero padded) on the 64x(32*len) gray image, binarised with a per-image Otsu threshold.
             (no official script exists - One-DM issue #6; this rule gives IoU 0.92 against the released IAM64_laplace)
Source crops: WordStylist-preprocessed CVL crops (64 x 256, word resized to h=64 keeping aspect and centre-padded with pure
white, or squashed to 256 if wider). Original-resolution CVL word crops are not on this cluster. We undo the padding by
keeping the columns that are not pure white (255), then resize to 64 x 32*len exactly like the IAM64 release.
"""
import os, sys, argparse
import numpy as np, cv2
from PIL import Image
from multiprocessing import Pool

SRC = '/cluster/datastore/aniketag/allData/CVL/allCrops_preprocess'
GT = '/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/gt'
K4 = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float32)


def unpad(g):
    """g: uint8 HxW gray WordStylist crop -> columns that are not pure-white padding."""
    cols = np.where((g < 255).any(0))[0]
    if cols.size == 0:
        return None
    return g[:, cols.min():cols.max() + 1]


def to_onedm(g, label):
    W = 32 * len(label)
    return np.array(Image.fromarray(g).resize((W, 64), Image.LANCZOS))


def laplace_of(g):
    L = cv2.filter2D(g.astype(np.float32), -1, K4, borderType=cv2.BORDER_CONSTANT)
    L8 = np.clip(L, 0, 255).astype(np.uint8)
    t, _ = cv2.threshold(L8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return ((L8 > t) * 255).astype(np.uint8)


def read_gt(fn):
    out, dropped = [], []
    for l in open(os.path.join(GT, fn), encoding='utf-8'):
        l = l.rstrip('\n')
        if not l.strip():
            continue
        head, _, lab = l.partition(' ')
        w, iid = head.split(',')
        if lab == '':
            dropped.append(iid)
            continue
        out.append((w, iid, lab))
    return out, dropped


def work(a):
    split, w, iid, lab, root = a
    g = cv2.imread(os.path.join(SRC, iid + '.png'), 0)
    if g is None:
        return ('missing', split, w, iid, lab)
    g = unpad(g)
    if g is None:
        return ('blank', split, w, iid, lab)
    im = to_onedm(g, lab)
    lp = laplace_of(im)
    d1 = os.path.join(root, 'CVL64-new', split, w); d2 = os.path.join(root, 'CVL64_laplace', split, w)
    os.makedirs(d1, exist_ok=True); os.makedirs(d2, exist_ok=True)
    cv2.imwrite(os.path.join(d1, iid + '.png'), cv2.cvtColor(im, cv2.COLOR_GRAY2BGR))
    cv2.imwrite(os.path.join(d2, iid + '.png'), lp)
    return ('ok', split, w, iid, lab)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='/cluster/datastore/aniketag/cvl_training/onedm/data')
    ap.add_argument('--workers', type=int, default=16)
    o = ap.parse_args()
    jobs = []
    for split, fn in [('train', 'cvlTrain.txt'), ('test', 'cvlTest_sorted.txt')]:
        items, dropped = read_gt(fn)
        print(split, fn, 'entries', len(items), 'dropped (empty label)', len(dropped))
        with open(os.path.join(o.root, f'dropped_empty_label_{split}.txt'), 'w') as f:
            f.write('\n'.join(dropped) + '\n')
        jobs += [(split, w, iid, lab, o.root) for w, iid, lab in items]
    with Pool(o.workers) as p:
        res = p.map(work, jobs, chunksize=256)
    from collections import Counter
    print(Counter((r[0], r[1]) for r in res))
    for split in ['train', 'test']:
        ok = [r for r in res if r[1] == split and r[0] == 'ok']
        with open(os.path.join(o.root, f'CVL64_{split}.txt'), 'w', encoding='utf-8') as f:
            for _, _, w, iid, lab in ok:
                f.write(f'{w},{iid} {lab}\n')
        bad = [r for r in res if r[1] == split and r[0] != 'ok']
        with open(os.path.join(o.root, f'skipped_{split}.txt'), 'w', encoding='utf-8') as f:
            for r in bad:
                f.write(' '.join(r[:1] + r[2:]) + '\n')
        print(split, 'written', len(ok), 'writers', len(set(r[2] for r in ok)), 'len<=9', sum(len(r[4]) <= 9 for r in ok))
