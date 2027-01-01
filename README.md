# CA-DIFF: Enhancing Stylistic Consistency in Handwriting Generation — A Diffusion Model Perspective

Official code for the paper

> Aniket Gurav, Sukalpa Chanda, Narayanan C. Krishnan.
> **CA-DIFF: enhancing stylistic consistency in handwriting generation — a diffusion model perspective.**
> International Journal on Document Analysis and Recognition (IJDAR) 29, 1445–1465 (2026).
> https://doi.org/10.1007/s10032-026-00623-4

CA-DIFF is a WordStylist-style latent diffusion U-Net in which a **Style Encoder (SE) block**
(multi-head cross-attention, image features = query, writer-style vectors = key/value) is inserted
after every spatial-transformer block in the input, middle and output stages of the U-Net.
The writer-style vectors (320 x 16 feature maps) come from a frozen **MobileNet-V2 writer classifier**,
averaged over *k* = 5 random word crops of the writer.

The repository contains the research code exactly as used for the paper (IAM, CVL, Norwegian/NorHand, GNHK),
plus the HTR and writer-classification code used for evaluation.

## Repository layout

| Folder | Content |
|---|---|
| `ca_diff/` | Diffusion model: training, inference/data generation, U-Net variants, configs, GT split files |
| `writer_classifier/` | MobileNet-V2 writer-classifier training / feature-extraction code (style encoder backbone, Table 3/4/9/10 judges) |
| `htr/` | HTR code (HTR-best-practices based) used for all CER/WER numbers (Tables 1, 2, 5, 7, 8) |
| `baselines/diffusionpen_ssad/` | Our training / generation code for the DiffusionPen and SSAD baselines on CVL, GNHK (and IAM re-runs) |
| `baselines/onedm_cvl/` | One-DM trained from scratch on CVL (same architecture as the official IAM release) |
| `download_parallel.sh` | Parallel, resumable download of all checkpoints, writer classifiers, HTR models and style caches |
| `CLUSTER_PATHS.md` | Where every model / data file lives on the training cluster (for the authors) |

## Main scripts (`ca_diff/`)

| Purpose | Dataset / split | Train | Generate (inference) | Config |
|---|---|---|---|---|
| CA-DIFF | IAM, WordStylist split | `trainMoreHeads.py` | `inference.py` | `config.py`, `configDataGenerationIam.py` |
| CA-DIFF | IAM, DiffusionPen split | `trainMoreHeadsDiffPen.py` | `inferenceStlyDiff_DiffPen.py` | `configDiffPen.py`, `configDataGenerationIamStyDiffDiffpenGt.py` |
| CA-DIFF | IAM, One-DM split | `trainMoreHeadsOneDm.py` | `inferenceStlyDiff_OneDm.py` | `configOneDmGT.py`, `configDataGenerationIamStyDiffOneDmGt.py` |
| CA-DIFF | CVL | `trainMoreHeadsCVL.py` | `inferenceCVL.py` | `configCVL.py` |
| CA-DIFF | Norwegian (NorHand) | `trainMoreHeadsNor.py` | `inferenceNorwegian.py` | `configNor.py` |
| CA-DIFF | GNHK | `trainMoreHeadsGNHQ.py` | `inferenceStlyDiff_GNHK.py` | `configGNHK.py`, `configDataGenerationGNHK.py` |
| Cross-dataset (Fig. 8) | IAM model on CVL / CVL model on IAM | – | `inferenceCVLonIamData.py`, `inferenceCvlModelOnIAM.py` | – |
| OOV (Fig. 8) | IAM | `trainOOV.py` | – | `configOOV.py` |

* U-Net with SE blocks: `unet2.py` (default), `unet2MidLayerDeactivate.py` / `unet2Norwegian.py` / `unet2OOV.py`
  (the variants selected inside the train scripts; `unet22*.py`, `unet3/4/5.py` are ablation variants, e.g. the
  "SE removed" runs of Section 7).
* Style embedding extraction (Eq. 5, mean of *k* crops): `feature_extractor.py`.
* Diffusion / EMA / dataset utilities: `utils/diffusion.py`, `utils/ema.py`, `utils/dataset.py`.
* Ground-truth split files: `gt/` (`gan.iam.tr_va.gt.filter27` = WordStylist IAM split, `diffPen.txt`,
  `IAM64_train.txt` = One-DM split, `cvlTrain.txt`, `gnhk_1.txt`, Norwegian list referenced in `configNor.py`).

All scripts are driven by the `config*.py` files: set `iam_path` (word-crop folder), `gt_train`,
`save_path`/`authorBasePath` (checkpoint dir), `globalStylePath` (pre-computed MobileNet style vectors) and run e.g.

```bash
cd ca_diff
python trainMoreHeads.py            # train on IAM (WordStylist split)
python inference.py                 # generate the synthetic training set with the trained checkpoint
```

Images are 64 x 256, encoded with the Stable-Diffusion VAE to 4 x 8 x 32 latents (as in WordStylist);
600 sampling steps are used for generation; classifier-free guidance is **not** used.

## Writer classifier (`writer_classifier/`)

MobileNet-V2 writer classifiers are trained per dataset (`inference.py`, `dataloader*.py`, `gnhkStyleDiff.py`, …).
The penultimate-layer feature map (320 x 16) is the style vector consumed by the SE block, and the same
classifiers are used as the writer-identification judges in Tables 3, 4, 9, 10.

## HTR (`htr/`)

`models.py` / `configIcdar2025.py` / `configIcdarNor2025.py`: the CNN-BiLSTM-CTC recogniser of
*Best practices for a handwritten text recognition system* (Retsinas et al.), trained on real + synthetic words.
Split files in `htr/data/` (IAM Aachen, CVL, GNHK, Norwegian folds).

## Pre-trained checkpoints, baselines, caches and data

**GitHub release [v1.0](https://github.com/aniketntnu/CA-Diff/releases/tag/v1.0)** (Releases tab, "Assets") holds every checkpoint
under 2 GB; asset name = bundle path with `/` replaced by `_`.
Everything, including the data caches and the pre-processed word crops, is in one bundle on the authors' cluster
(31 GB without synthetic images, 253,784 files, md5-verified):

```
diffusion/IAM_WordStylistSplit/{ckpt,ema_ckpt}.pt            Table 1/3/6 IAM row
diffusion/IAM_DiffusionPenSplit/{ckpt_DiffPen,ema_ckpt_diffPenGt_1}.pt   Table 2/4/6 (DiffusionPen split)
diffusion/IAM_OneDMSplit/{ckpt_oneDmGt,ema_ckpt_oneDmGt}.pt   Table 2/4/6 (One-DM split)
diffusion/IAM_rebuttal/                                        revision re-trains on the DiffPen / One-DM splits (incl. mid-SE-only ablation)
diffusion/CVL/, diffusion/CVL_rebuttal_phase2/                CVL
diffusion/Norwegian/                                           NorHand
diffusion/GNHK/                                                GNHK
writer_classifier/{IAM,CVL,Norwegian,GNHK}/                    MobileNet-V2 style encoders / judges (+ ImageNet init)
htr/icdar2025/                                                 all HTR checkpoints (real, +WordStylist, +DiffPen, +SSAD, +CA-DIFF, per dataset, Table 5 k-ablation)
baselines/{DiffusionPen_CVL,DiffusionPen_GNHK,SSAD_IAM,SSAD_CVL,SSAD_GNHK}/   baselines we trained (code: baselines/diffusionpen_ssad/)
baselines/OneDM_CVL/OneDM_CVL_ep1000.pt                        One-DM trained from scratch on CVL (code: baselines/onedm_cvl/; not used in the paper)
supporting/stableDiffusion_vae/                                SD-1.5 VAE used for the 4x8x32 latents
style_cache/*.pkl                                              pre-computed MobileNet style vectors and VAE latents
data/{IAM,CVL,Norwegian,GNHK}/                                 64x256 pre-processed word crops + GT lists used for training
synthetic_outputs_72GB/                                        generated training images (only with INCLUDE_SYNTH=1)
```

One-DM on IAM uses the authors' released `One-DM-ckpt.pt` (not re-trained); DiffusionPen IAM uses the authors' release.
Norwegian DiffusionPen/SSAD baseline checkpoints were not retained.

Download (resumable, parallel, one SSH password prompt; authors' cluster):

```bash
scp aniketag@fulla-login.hiof.no:/cluster/datastore/aniketag/paper_backup_2026/ca_diff_models/download_parallel.sh . && bash download_parallel.sh ~/ca_diff_backup 6
```

IAM, CVL, GNHK and NorHand are third-party datasets; the crops in the bundle are for the authors only and are
not redistributed on GitHub. Obtain the datasets from their owners and pre-process them to 64 x 256 as in WordStylist.

## Citation

```bibtex
@article{gurav2026cadiff,
  title   = {CA-DIFF: enhancing stylistic consistency in handwriting generation---a diffusion model perspective},
  author  = {Gurav, Aniket and Chanda, Sukalpa and Krishnan, Narayanan C.},
  journal = {International Journal on Document Analysis and Recognition (IJDAR)},
  volume  = {29},
  pages   = {1445--1465},
  year    = {2026},
  doi     = {10.1007/s10032-026-00623-4}
}
```

## Acknowledgements

Built on [WordStylist](https://github.com/koninik/WordStylist) (Nikolaidou et al., ICDAR 2023) and
[HTR-best-practices](https://github.com/georgeretsi/HTR-best-practices). Funded by the Norwegian Research Council,
Hugin-Munin project (No. 328598); compute from the Simula eX3 infrastructure (No. 270053).
