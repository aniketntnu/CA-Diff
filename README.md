# CA-DIFF: Enhancing Stylistic Consistency in Handwriting Generation — A Diffusion Model Perspective

Official code, checkpoints, generated data and evaluation tools for

> Aniket Gurav, Sukalpa Chanda, Narayanan C. Krishnan.
> **CA-DIFF: enhancing stylistic consistency in handwriting generation — a diffusion model perspective.**
> International Journal on Document Analysis and Recognition (IJDAR) 29, 1445–1465 (2026).
> https://doi.org/10.1007/s10032-026-00623-4 (open access)

CA-DIFF is a WordStylist-style latent diffusion U-Net in which a **Style Encoder (SE) block**
(multi-head cross-attention; U-Net feature map = query, writer-style vectors = key/value) follows every
spatial-transformer block in the input, middle and output stages of the U-Net (Fig. 5 of the paper).
The writer-style vectors (320 x 16 feature maps) come from a frozen **MobileNet-V2 writer classifier**
and are averaged over *k* = 5 random word crops of the writer (Eq. 5). No writer IDs are used at inference.

> **Start here:** [WHERE_IS_EVERYTHING.pdf](WHERE_IS_EVERYTHING.pdf) — one document listing every file (code, checkpoints, data, generated images, caches), where it is, direct download links and how to run.
> The complete build session of this repository is in [docs/chat/](docs/chat/) (secret-redacted Claude Code transcript, Markdown + raw jsonl); feeding it to Claude Code together with the PDF recovers the whole setup.

---

## Contents

1. [Where everything is](#1-where-everything-is)
2. [Repository layout](#2-repository-layout)
3. [Installation](#3-installation)
4. [Data preparation](#4-data-preparation)
5. [Writer classifier / style encoder](#5-writer-classifier--style-encoder)
6. [Training CA-DIFF](#6-training-ca-diff)
7. [Generating synthetic handwriting](#7-generating-synthetic-handwriting)
8. [Evaluation: HTR, writer identification, FID/KID/HWD/perceptual](#8-evaluation)
9. [Baselines](#9-baselines)
10. [Paper table → files map](#10-paper-table--files-map)
11. [Citation](#11-citation)

---

## 1. Where everything is

| What | Where | Notes |
|---|---|---|
| **Code** | this repository | see layout below |
| **All checkpoints** (diffusion, writer classifiers, HTR, baselines, VAE) | GitHub release **[v1.0](https://github.com/aniketntnu/CA-Diff/releases/tag/v1.0)** → "Assets" | every file < 2 GB; full list with direct links in **[ASSETS.md](ASSETS.md)** |
| **Training data** (64x256 word crops: IAM, CVL, Norwegian, GNHK) | release v1.0, files `data_<dataset>_allCrops_preprocess.tar.partNN` | `cat X.tar.part* \| tar -xf -`; third-party datasets, see licence note in §4 |
| **Generated (synthetic) images** used for the HTR experiments | release v1.0, files `synth_*.tar.partNN` | one archive per model / split, see [ASSETS.md](ASSETS.md) |
| **Pre-computed style vectors / VAE latents** (`*.pkl`, 8.7 GB) | release v1.0, files `style_cache_*` (the 4.8 GB IAM latent cache is split: `cat style_cache_IAM_imageWordLineVae3.pkl.part* > imageWordLineVae3.pkl`) | optional: recomputable with `ca_diff/feature_extractor.py` and the VAE |
| Everything above in one tree | authors' cluster bundle | `scp aniketag@fulla-login.hiof.no:/cluster/datastore/aniketag/paper_backup_2026/ca_diff_models/download_parallel.sh . && bash download_parallel.sh ~/ca_diff_backup 6` |
| Cluster paths of every original file | [CLUSTER_PATHS.md](CLUSTER_PATHS.md) | for the authors |
| Paper | https://doi.org/10.1007/s10032-026-00623-4 | |

Release asset names are the bundle paths with `/` replaced by `_`, e.g.
`diffusion/IAM_WordStylistSplit/ema_ckpt.pt` → `diffusion_IAM_WordStylistSplit_ema_ckpt.pt`:

```bash
wget https://github.com/aniketntnu/CA-Diff/releases/download/v1.0/diffusion_IAM_WordStylistSplit_ema_ckpt.pt
```

## 2. Repository layout

| Folder | Content |
|---|---|
| `ca_diff/` | CA-DIFF: training (`trainMoreHeads*.py`), generation (`inference*.py`), U-Nets with SE blocks (`unet2*.py`), style extraction (`feature_extractor.py`), configs (`config*.py`), diffusion utilities (`utils/`), GT split files (`gt/`) |
| `writer_classifier/` | MobileNet-V2 writer-classifier training and feature extraction (style encoder backbone and writer-ID judges) |
| `htr/` | HTR code used for every CER/WER number (based on *HTR-best-practices*, Retsinas et al.) with split files in `htr/data/` |
| `baselines/diffusionpen_ssad/` | Our DiffusionPen and SSAD training / generation code for CVL, GNHK and IAM re-runs |
| `baselines/onedm_cvl/` | One-DM trained from scratch on CVL (same architecture as the official IAM release) |
| `metrics/hwd_fid_kid/` | HWD / FID / KID scripts used for Table 6 (`hwdBatch3*.py` per dataset) and the run logs in `metrics/logs/` |
| `metrics/perceptual_piq/` | LPIPS, DISTS, HaarPSI, MDSI, FSIM, GMSD, VSI, BRISQUE with `piq` (`iqa_run.py`, example sbatch) |
| `scripts/list_release_assets.py` | regenerates [ASSETS.md](ASSETS.md) from the GitHub release |
| `download_parallel.sh` | parallel, resumable download of the complete cluster bundle (authors) |
| `requirements.txt` | the environment the paper was run with |

The code is the research code used for the paper; paths are configured in the `config*.py` files rather than on the command line.

## 3. Installation

```bash
git clone https://github.com/aniketntnu/CA-Diff.git && cd CA-Diff
conda create -n cadiff python=3.8 -y && conda activate cadiff
pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

You also need the Stable-Diffusion 1.5 VAE (only the `vae/` sub-folder is used, to encode 64x256 images into 4x8x32 latents).
Either download `supporting_stableDiffusion_vae_*` from the release into a folder `stableDiffusion/vae/`, or use
`runwayml/stable-diffusion-v1-5` from Hugging Face. Point `--stable_dif_path` at the folder that contains `vae/`.

## 4. Data preparation

IAM, CVL, GNHK and NorHand are third-party datasets. The pre-processed crops attached to the release are provided for
reproducibility of the paper; please also obtain the original datasets and respect their licences
(IAM: https://fki.tic.heia-fr.ch/databases/iam-handwriting-database, CVL: https://cvl.tuwien.ac.at/research/cvl-databases/,
GNHK: https://github.com/GoodNotes/GNHK-dataset, NorHand: National Library of Norway).

Pre-processing = WordStylist pre-processing: every word image is placed on a white 64x256 canvas, height scaled to 64 while
keeping the aspect ratio (`ca_diff/prepare_images.py`). One folder per dataset:

| Dataset | Release archive | Extracted folder | GT list used for training (`gt_train`) | Writers |
|---|---|---|---|---|
| IAM, WordStylist split (44K) | `data_IAM_allCrops_preprocess.tar.part*` | `allCrops_preprocess/` | `ca_diff/gt/gan.iam.tr_va.gt.filter27` | 339 |
| IAM, DiffusionPen split (55K) | same images | same | `ca_diff/gt/diffPen.txt` | |
| IAM, One-DM split (63K) | same images | same | `ca_diff/gt/IAM64_train.txt` | |
| CVL (85K) | `data_CVL_allCrops_preprocess.tar.part*` | `allCrops_preprocess/` | `ca_diff/gt/cvlTrain.txt` (test: `cvlTest_sorted.txt`) | 283 |
| Norwegian / NorHand (7K) | `data_Norwegian_allCrops_preprocess.tar.part*` | `allCrops_preprocess_norwegian/` | `gt/norwegian9000_train_0_All.filter27` (in the archive) | |
| GNHK (22K) | `data_GNHK_allCrops_preprocess.tar.part*` | `allCrops_preprocess/` | `ca_diff/gt/gnhk_1.txt` (HTR: `gnhk_1_ocr*.txt`) | 1 page = 1 writer |

GT line format is WordStylist's: `<image-id>,<writer> <transcription>`.

## 5. Writer classifier / style encoder

One MobileNet-V2 writer classifier is trained per dataset on the real crops (ImageNet init `writer_classifier_mobilenet_v2-b0353104.pth`).
Its penultimate feature map (320 x 16) is the style vector consumed by the SE block, and the same network is the
writer-identification judge of Tables 3, 4, 9, 10.

| Dataset | Train script (`writer_classifier/`) | Released weights |
|---|---|---|
| IAM | `writerClassificationIcdar.py`, `styleEncoder.py` | `writer_classifier_IAM_iam_style_diffusionpen_triplet.pth` (style extractor used at train/inference time) |
| CVL | `mobileNetCVL_2.py` | `writer_classifier_CVL_styCrossAttentionTrain10Head.pt`, `..._mobileNetCVL_2.pt` |
| Norwegian | `mobileNetTrainNor.py` | `writer_classifier_Norwegian_mobileNetNorwegian.pt` |
| GNHK | `gnhkStyleDiff.py` | `writer_classifier_GNHK_gnhkFeatureExtractionStyleDiff.pt` |

The networks are defined in `writer_classifier/GRRNNModifiedWord.py` (`mobilenet_v2`, `MobileNetV2WithHook`).
Style vectors for all training crops are pre-computed once and cached as a pickle (`globalStylePath` in the configs;
the cached pickles are in the cluster bundle `style_cache/`). `ca_diff/feature_extractor.py` computes them on the fly
otherwise: *k* random crops of the writer → MobileNet feature maps → mean (Eq. 5).

## 6. Training CA-DIFF

Edit the config for the dataset (image folder `iam_path`, GT file `gt_train`, checkpoint folder `save_path` /
`authorBasePath`, style cache `globalStylePath`), then run the matching script. Default hyper-parameters are the paper's:
`--emb_dim 320 --num_heads 4 --num_res_blocks 4 --batch_size 512 --epochs 3000` (the released checkpoints are at 1000–1390 epochs),
AdamW lr 1e-4, EMA, 1000 diffusion steps, latent 4x8x32.

| Dataset / split | Config | Command |
|---|---|---|
| IAM, WordStylist split | `config.py` | `cd ca_diff && python trainMoreHeads.py --device cuda:0` |
| IAM, DiffusionPen split | `configDiffPen.py` | `python trainMoreHeadsDiffPen.py` |
| IAM, One-DM split | `configOneDmGT.py` | `python trainMoreHeadsOneDm.py` |
| CVL | `configCVL.py` | `python trainMoreHeadsCVL.py` |
| Norwegian | `configNor.py` | `python trainMoreHeadsNor.py` |
| GNHK | `configGNHK.py` | `python trainMoreHeadsGNHQ.py` |
| OOV model (Fig. 8) | `configOOV.py` | `python trainOOV.py` |

Useful flags: `--loadPrev 1` resumes from `authorBasePath`; `--stopFlag <file>` stops cleanly when the file contains `1`;
`--vaeFromDict 1` uses cached VAE latents (`imageWordLineVae3.pkl` etc. in the bundle), `0` encodes on the fly.
Checkpoints are written as `<save_path>/models/ckpt.pt` and `ema_ckpt.pt` (use the EMA one for generation).

Ablations of Section 7 (one SE block removed) are obtained with the U-Net variants `unet3.py` / `unet4.py` / `unet5.py`
selected inside the training script; `unet2MidLayerDeactivate.py` is the "mid-SE-only" variant used in the revision.

## 7. Generating synthetic handwriting

The inference scripts regenerate the full training list of the corresponding split with the trained model
(one synthetic image per real image, same writer, same text), which is what Table 1/2 augment the HTR with.
Set `authorBasePath`/`ckptModelName` in the `configDataGeneration*.py` to the checkpoint and the dump folder `dumpPath`
in the script, then:

| Dataset / split | Script | Config | Checkpoint (release) |
|---|---|---|---|
| IAM, WordStylist split | `inference.py` | `configDataGenerationIam.py` | `diffusion_IAM_WordStylistSplit_ema_ckpt.pt` |
| IAM, DiffusionPen split | `inferenceStlyDiff_DiffPen.py` | `configDataGenerationIamStyDiffDiffpenGt.py` | `diffusion_IAM_DiffusionPenSplit_ema_ckpt_diffPenGt_1.pt` |
| IAM, One-DM split | `inferenceStlyDiff_OneDm.py` | `configDataGenerationIamStyDiffOneDmGt.py` | `diffusion_IAM_OneDMSplit_ema_ckpt_oneDmGt.pt` |
| CVL | `inferenceCVL.py` | `configCVL.py` | `diffusion_CVL_ema_ckpt.pt` |
| Norwegian | `inferenceNorwegian.py` | `configNor.py` | `diffusion_Norwegian_ema_ckpt.pt` |
| GNHK | `inferenceStlyDiff_GNHK.py` | `configDataGenerationGNHK.py` | `diffusion_GNHK_4head_res_GNHK_ema_styleDiff.pt` |
| IAM model → CVL writers / CVL model → IAM writers (Fig. 8) | `inferenceCVLonIamData.py`, `inferenceCvlModelOnIAM.py` | | |

Generation settings: 600 DDPM sampling steps, no classifier-free guidance, `--styleSamples k` style crops per writer
(`k` = 1..4 reproduces Table 5; training used 5), `--sidChange 1` swaps the writer, `--ocr 1` runs the HTR on the
generated batch and logs CER.

The images generated for the paper are on the release as `synth_*.tar.part*`
(e.g. `synth_CADIFF_IAM_WordStylistSplit`, `synth_CADIFF_CVL`, `synth_baseline_SSAD_IAM_CVL_GNHK`, see [ASSETS.md](ASSETS.md)),
so the HTR experiments can be repeated without regenerating.

## 8. Evaluation

### HTR (Tables 1, 2, 5, 7, 8)
`htr/` is the CNN-BiLSTM-CTC recogniser of *Best practices for a handwritten text recognition system*.
Edit `htr/configIcdar2025.py` (`iamImageFolder` = real crops, `extraLoaderDatasetFolder*` = synthetic folder(s),
`extraLoaderTrainFile*` = their GT list) and run

```bash
cd htr
python train_htr_icdar2025.py            # IAM: real + synthetic (WordStylist split)
python train_htr_icdar2025_StylDiffDiffPenGt.py   # IAM, DiffusionPen split
python train_htr_icdar2025_oneDm.py      # IAM, One-DM split
python train_htrCvlIcdar.py              # CVL
python train_htr_Nor_icdar2025.py        # Norwegian (configIcdarNor2025.py)
python train_htr_icdar2025_GnhkDiffpen.py   # GNHK
python train_htr_icdar2025_K_1_2_4.py    # Table 5 (k ablation)
python test_htrICDAR2025.py              # CER / WER on the fixed test split (alphabetic words, <= 10 chars)
```

Real-only baselines use the same scripts with `--extraLoader 0`. The trained HTR checkpoints are on the release
(`htr_icdar2025_*`), e.g. `htr_icdar2025_trained_IAM_bestWER_0.12473304473304474_.pt` (IAM real + CA-DIFF).

### Writer identification (Tables 3, 4, 9, 10)
Run the per-dataset writer classifier (§5) in test mode on the generated images; `writer_classifier/inference.py`
/ `simpleWord2*.py` report the accuracy of predicting the conditioning writer.

### FID, KID, HWD and perceptual metrics (Table 6)
`metrics/hwd_fid_kid/hwdBatch3.py` (IAM), `hwdBatch3CVL.py`, `hwdBatch3Nor.py` compute HWD, FID and KID with the
[HWD package](https://github.com/aimagelab/HWD) (Pippi et al.) between the real crops of the training split and the
generated set, pairing real/generated images by image id; per-image results used for the paper are on the release
(`metrics_hwd_per_image_results_paper1.tar`) and the run logs are in `metrics/logs/`.
`metrics/perceptual_piq/iqa_run.py` computes LPIPS, DISTS, HaarPSI, MDSI, FSIM, GMSD, VSI and BRISQUE with
[`piq`](https://github.com/photosynthesis-team/piq) on the same pairs (`sets_*.json` list the pairs; see `run_example.sbatch`).

## 9. Baselines

| Baseline | What we used | Code | Weights |
|---|---|---|---|
| WordStylist | official code/weights on IAM; trained by us on CVL, Norwegian, GNHK | https://github.com/koninik/WordStylist (`ca_diff/train.py` is our copy) | `baselines_WordStylist_CVL_*`, `baselines_WordStylist_Norwegian_*`, `baselines_WordStylist_GNHK_*`; images: `synth_baseline_WordStylist_IAM_authorModel`, `synth_baseline_WordStylist_CVL`, Norwegian inside `synth_CADIFF_Norwegian` |
| StylusAI (Table 3 row) | our re-implementation trained on IAM (WordStylist and One-DM splits) | `ca_diff/configStylus.py`, `configOneDmGTStylusAI.py` | `baselines_StylusAI_IAM_*` |
| DiffusionPen | official IAM release; trained by us on CVL, GNHK | `baselines/diffusionpen_ssad/` (`train.py`, `regenerate*.py`, `configCVL.py`, `configStylGNHK.py`) | `baselines_DiffusionPen_CVL_*`, `baselines_DiffusionPen_GNHK_*` |
| SSAD (TS strategy) | trained by us on IAM, CVL, GNHK | `baselines/diffusionpen_ssad/ssad.py`, `regenerateSSAD*.py` | `baselines_SSAD_IAM_*`, `baselines_SSAD_CVL_*`, `baselines_SSAD_GNHK_*` |
| One-DM | official IAM release (https://github.com/dailenson/One-DM) | | our CVL re-train: `baselines/onedm_cvl/`, `baselines_OneDM_CVL_OneDM_CVL_ep1000.pt` (not used in the paper) |

Norwegian DiffusionPen/SSAD checkpoints were not retained; their generated images are included in `synth_*` where available.

## 10. Paper table → files map

| Table / Figure | Model checkpoint | Synthetic images | Evaluator |
|---|---|---|---|
| Table 1 IAM | `diffusion_IAM_WordStylistSplit_ema_ckpt.pt` | `synth_CADIFF_IAM_WordStylistSplit` | `htr_icdar2025_trained_IAM_*` |
| Table 1 CVL | `diffusion_CVL_ema_ckpt.pt` | `synth_CADIFF_CVL` | `htr_icdar2025_cvl_*` |
| Table 1 Norwegian | `diffusion_Norwegian_ema_ckpt.pt` | `synth_CADIFF_Norwegian` | `htr_icdar2025_norwegian_*` |
| Table 1 GNHK | `diffusion_GNHK_4head_res_GNHK_ema_styleDiff.pt` | `synth_CADIFF_GNHK_and_DiffPen_GNHK` | `htr_icdar2025_diffpen_gnhk_*` |
| Table 2 / 4 DiffusionPen split | `diffusion_IAM_DiffusionPenSplit_*`, revision: `diffusion_IAM_rebuttal_*diffPenGt*` | `synth_CADIFF_IAM_DiffusionPenSplit` | `htr_icdar2025_ckpt_diffPenGt_*` |
| Table 2 / 4 One-DM split | `diffusion_IAM_OneDMSplit_*`, revision: `diffusion_IAM_rebuttal_*OneDMGt*` | `synth_CADIFF_IAM_OneDMSplit` | `htr_icdar2025_oneDmSyntheticIAM_*` |
| Table 3 / 4 writer acc. | same | same | `writer_classifier_*` |
| Table 5 (k = 1..4) | `diffusion_IAM_WordStylistSplit_ema_ckpt.pt` with `--styleSamples k` | `synth_CADIFF_IAM_k_ablation_Table5` | `htr_icdar2025_k_5.pt` |
| Tables 7–12 (SE removed) | `unet3/4/5.py` variants (re-train) | `synth_CADIFF_IAM_ablation_midSEdrop` | |
| Table 13 / 14 | rows taken from Tables 1–6; mean pooling = released models | | |
| Fig. 8 OOV | `ca_diff/trainOOV.py` (checkpoint in cluster bundle `diffusion/…/OOV`) | | |

## Reproducibility status

| Result | Reproducible from the release? |
|---|---|
| Tables 1–6, Figs. 1–3, 6–8 (CA-DIFF on IAM/CVL/Norwegian/GNHK, writer-ID, HTR, FID/KID/HWD, perceptual) | **Yes**: checkpoints, training crops, generated images, evaluators and metric scripts are all on the release |
| Table 5 (k = 1..4) | Yes: generated sets `synth_CADIFF_IAM_k_ablation_Table5`, HTR `htr_icdar2025_k_5.pt` |
| Tables 7–12 (one SE block removed) | Partly: the mid-SE-drop generated set is on the release; the input-SE / output-SE removed checkpoints were not kept and must be re-trained with the `unet3/4/5.py` variants |
| Baselines DiffusionPen / SSAD on IAM, CVL, GNHK | Yes (our checkpoints + generated images on the release) |
| Baselines DiffusionPen / SSAD on Norwegian | No: checkpoints and images were not kept |
| WordStylist baselines | Yes (CVL, Norwegian, GNHK checkpoints + images on the release; IAM = official model, its images `synth_baseline_WordStylist_IAM_authorModel`) |
| One-DM / DiffusionPen official IAM rows | Use the authors' released weights |

All `config*.py` files contain the authors' cluster paths; change `iam_path`, `gt_train`, `authorBasePath`,
`globalStylePath`, `stable_dif_path` and the dump folders before running.

## 11. Citation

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

Built on [WordStylist](https://github.com/koninik/WordStylist) (Nikolaidou et al., ICDAR 2023),
[DiffusionPen](https://github.com/koninik/DiffusionPen), [HTR-best-practices](https://github.com/georgeretsi/HTR-best-practices)
and the writer-identification code of He & Schomaker. Funded by the Norwegian Research Council, Hugin-Munin project
(No. 328598); compute from the Simula eX3 infrastructure (No. 270053).
