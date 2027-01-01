"""Architecture + output checks for a One-DM-CVL snapshot.
usage: check_ckpt.py <cvl_snapshot.pt> [generated_dir]
 1. keys / shapes / dtypes identical to the official IAM One-DM-ckpt.pt
 2. the IAM correction pipeline's model construction (word_error_correction_repo/one_dm + configs/IAM64.yml, as in
    final_v2/final_od.py) loads the snapshot with strict=True
 3. generated images (official test.py output) are not blank
"""
import os, sys, glob
import numpy as np, torch
from PIL import Image

ck_path = sys.argv[1]
IAM = '/cluster/datastore/aniketag/newWordStylist/One-DM-official/One-DM-ckpt.pt'
a = torch.load(ck_path, map_location='cpu'); b = torch.load(IAM, map_location='cpu')
ka, kb = set(a), set(b)
shape_mismatch = [k for k in ka & kb if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype]
print(f'[arch] CVL tensors {len(a)}, IAM tensors {len(b)}, only-in-CVL {len(ka-kb)}, only-in-IAM {len(kb-ka)}, '
      f'shape/dtype mismatches {len(shape_mismatch)}')
print(f'[arch] params CVL {sum(v.numel() for v in a.values()):,}  IAM {sum(v.numel() for v in b.values()):,}')
assert ka == kb and not shape_mismatch, 'ARCHITECTURE MISMATCH'
print('[arch] IDENTICAL key set and shapes -> PASS')

# pipeline construction exactly like final_od.py (one_dm working copy, IAM64.yml)
REPO = '/cluster/datastore/aniketag/word_error_correction_repo'
od = os.path.join(REPO, 'one_dm')
cwd = os.getcwd(); os.chdir(od); sys.path.insert(0, od)
for m in [m for m in list(sys.modules) if m.split('.')[0] in ('models', 'parse_config', 'data_loader', 'utils')]:
    del sys.modules[m]
from parse_config import cfg, cfg_from_file, assert_and_infer_cfg
from models.unet import UNetModel
cfg_from_file('configs/IAM64.yml'); assert_and_infer_cfg()
unet = UNetModel(in_channels=cfg.MODEL.IN_CHANNELS, model_channels=cfg.MODEL.EMB_DIM, out_channels=cfg.MODEL.OUT_CHANNELS,
                 num_res_blocks=cfg.MODEL.NUM_RES_BLOCKS, attention_resolutions=(1, 1), channel_mult=(1, 1),
                 num_heads=cfg.MODEL.NUM_HEADS, context_dim=cfg.MODEL.EMB_DIM)
r = unet.load_state_dict(a, strict=True)
print('[pipeline] word_error_correction_repo/one_dm UNetModel.load_state_dict(strict=True):', r, '-> PASS')
os.chdir(cwd)

if len(sys.argv) > 2:
    fs = sorted(glob.glob(os.path.join(sys.argv[2], '*', '*.png')))
    st = []
    for f in fs:
        x = np.asarray(Image.open(f).convert('L'), dtype=np.float32) / 255.
        st.append((x.std(), (x < 0.5).mean(), x.shape[1]))
    st = np.array(st)
    blank = int((st[:, 0] < 0.02).sum()) if len(st) else -1
    print(f'[samples] {len(fs)} images in {len(set(os.path.dirname(f) for f in fs))} writer folders; '
          f'pixel std mean {st[:,0].mean():.3f}, ink fraction mean {st[:,1].mean():.3f}, blank (std<0.02) {blank}')
