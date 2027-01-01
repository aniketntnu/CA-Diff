#!/usr/bin/env python3
"""Regenerate ASSETS.md: one row per file attached to GitHub release v1.0 (name, size, direct link).
Usage:  python scripts/list_release_assets.py > ASSETS.md
"""
import json, urllib.request, sys
from collections import OrderedDict

REPO, TAG = "aniketntnu/CA-Diff", "v1.0"
url = f"https://api.github.com/repos/{REPO}/releases/tags/{TAG}"
rel = json.load(urllib.request.urlopen(url))
assets = sorted(rel["assets"], key=lambda a: a["name"])

GROUPS = OrderedDict([
    ("diffusion_IAM_WordStylistSplit", "CA-DIFF, IAM, WordStylist split (Tables 1, 3, 6)"),
    ("diffusion_IAM_DiffusionPenSplit", "CA-DIFF, IAM, DiffusionPen official split (Tables 2, 4, 6)"),
    ("diffusion_IAM_OneDMSplit", "CA-DIFF, IAM, One-DM official split (Tables 2, 4, 6)"),
    ("diffusion_IAM_rebuttal", "CA-DIFF, IAM, revision re-trains (DiffPen / One-DM splits, mid-SE-only ablation)"),
    ("diffusion_CVL_rebuttal", "CA-DIFF, CVL, revision re-train"),
    ("diffusion_CVL", "CA-DIFF, CVL (Tables 1, 3, 6)"),
    ("diffusion_Norwegian", "CA-DIFF, Norwegian / NorHand (Tables 1, 3)"),
    ("diffusion_GNHK", "CA-DIFF, GNHK (Tables 1, 3, 6)"),
    ("writer_classifier", "MobileNet-V2 writer classifiers = style encoders and writer-ID judges"),
    ("htr_icdar2025", "HTR checkpoints (CNN-BiLSTM-CTC) trained on real / real+synthetic words"),
    ("baselines_DiffusionPen", "Baseline: DiffusionPen trained by us"),
    ("baselines_SSAD", "Baseline: SSAD trained by us"),
    ("baselines_OneDM", "Baseline: One-DM trained from scratch on CVL"),
    ("baselines_WordStylist", "Baseline: WordStylist trained by us (CVL, Norwegian, GNHK)"),
    ("baselines_StylusAI", "Baseline: StylusAI-style re-implementation on IAM (Table 3 row)"),
    ("supporting", "Supporting weights (Stable-Diffusion 1.5 VAE)"),
    ("style_cache", "Pre-computed MobileNet style vectors and VAE latent caches (`globalStylePath` / `vaeFromDict`)"),
    ("metrics", "Per-image HWD / distance results behind Table 6"),
    ("data_", "Training data: 64x256 pre-processed word crops (tar parts, see below)"),
    ("synth_", "Generated (synthetic) word images used for HTR augmentation (tar parts, see below)"),
])

def group_of(name):
    for k in GROUPS:
        if name.startswith(k):
            return k
    return "other"

rows = OrderedDict((k, []) for k in GROUPS); rows["other"] = []
for a in assets:
    rows[group_of(a["name"])].append(a)

total = sum(a["size"] for a in assets)
print(f"# Release assets ({TAG})\n")
print(f"{len(assets)} files, {total/1e9:.2f} GB. Release page: https://github.com/{REPO}/releases/tag/{TAG}\n")
print("Download any file with `wget <link>`; the asset name is the bundle path with `/` replaced by `_`.\n")
print("Multi-part archives: download all parts of a set, then `cat NAME.tar.part* | tar -xf -`.\n")
for k, title in list(GROUPS.items()) + [("other", "Other")]:
    if not rows[k]:
        continue
    print(f"## {title}\n")
    print("| File | Size | Link |\n|---|---:|---|")
    for a in rows[k]:
        mb = a["size"] / 1e6
        size = f"{mb/1000:.2f} GB" if mb >= 1000 else f"{mb:.0f} MB"
        print(f"| `{a['name']}` | {size} | [download]({a['browser_download_url']}) |")
    print()
