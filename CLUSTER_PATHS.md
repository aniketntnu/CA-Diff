# Cluster locations (authors' reference, fulla-login.hiof.no)

## Code (live working copies)
| What | Path |
|---|---|
| CA-DIFF diffusion code (this repo's `ca_diff/`) | `/cluster/datastore/aniketag/newWordStylist/wordStylist2/WordStylist/` |
| Writer classifier code (`writer_classifier/`) | `/cluster/datastore/aniketag/writerClassification/writer-identification/` |
| HTR code (`htr/`) | `/cluster/datastore/aniketag/newHTR/icpr/HTR-best-practices/` |
| Baselines trained by us (DiffusionPen / SSAD on CVL, GNHK, Nor) | `/cluster/datastore/aniketag/newWordStylist/clone/` (repo aniketntnu/diffusionPen2) |

## Bundle (symlinks to everything below; used by `download_parallel.sh`)
`/cluster/datastore/aniketag/paper_backup_2026/ca_diff_models/`

## Diffusion checkpoints
| Split | Path |
|---|---|
| IAM, WordStylist split | `allData/wordStylist/models/IAM/styCrossAttention/models/{ckpt,ema_ckpt}.pt` |
| IAM, DiffusionPen split | `allData/wordStylist/models/icdar2025/IAM/styCrossAttentionTrain10HeadOneDmGt/models/ckpt_DiffPen.pt/models/{ckpt_DiffPen,ema_ckpt_diffPenGt_1}.pt` |
| IAM, One-DM split | `allData/wordStylist/models/icdar2025/IAM/styCrossAttentionTrain10HeadOneDmGt/models/ckpt_oneDmGt.pt/models/{ckpt_oneDmGt,ema_ckpt_oneDmGt}.pt` |
| CVL | `allData/wordStylist/models/icdar2025/CVL/models/{ckpt,ema_ckpt}.pt`; rebuttal retrain: `.../CVL/rebutal/phase2/models/` |
| Norwegian | `allData/wordStylist/models/Norwegian/Mse_Nor_text_4Res_Style/models/{ckpt,ema_ckpt}.pt` |
| GNHK | `allData/wordStylist/models/icdar2025/GNHK/rebutal/models/styleDiff/4head_res_GNHK_{,ema_}styleDiff.pt` |
| OOV (Fig. 8) | `allData/wordStylist/models/icdar2025/IAM/OOV/models/models/ckpt_OOV.pt` |

(all relative to `/cluster/datastore/aniketag/`)

## Writer classifiers (MobileNet-V2)
| Dataset | Path |
|---|---|
| ImageNet init | `writerClassification/writer-identification/model/mobilenet_v2-b0353104.pth` |
| IAM style extractor | `newWordStylist/wordStylist2/WordStylist/models/iam_style_diffusionpen_triplet.pth` |
| CVL | `writerClassification/writer-identification/model/icdar/cvl/{styCrossAttentionTrain10Head,mobileNetCVL_2,cvlDiffpenTriplet,cvlMidLayerDeactivate}.pt` |
| Norwegian | `writerClassification/writer-identification/model/icdar/mobileNetNorwegian.pt` |
| GNHK | `writerClassification/writer-identification/model/icdar/gnhk/gnhkFeatureExtraction{,StyleDiff}.pt` |

## HTR checkpoints
`newHTR/icpr/HTR-best-practices/model/icdar2025/` — sub-folders `trained/IAM` (real IAM), `ckpt_diffPenGt`,
`oneDmSyntheticIAM`, `cvl` (+ `rebutal/{DiffPen,SSAD}`), `norwegian`, `diffpen/gnhk`, `variability`, `k` (Table 5).

## Pre-computed style vectors / VAE latents
| File | Use |
|---|---|
| `allData/wordStylist/cropWriterStyleEmbMobilenetV2.pkl` | IAM per-crop MobileNet style vectors |
| `allData/wordStylist/writerStyleEmb.pkl`, `writerStyleImagesDiffPen_emb.pkl` | IAM writer-level style vectors (WordStylist / DiffPen split) |
| `allData/wordStylist/imageWordLineVae3.pkl` | IAM VAE latents cache |
| `allData/CVL/cropWriterStyleEmbMobilenetV2CVL_WriterTrain.pkl`, `imageWordCVLVae.pkl` | CVL style vectors / VAE latents |
| `allData/norwegian/cropWrterClassStyEmbMobilenetV2Nor.pkl` | Norwegian style vectors |

## Data (word crops, 64x256 pre-processed)
| Dataset | Path |
|---|---|
| IAM | `allData/wordStylist/allCrops_preprocess/` |
| CVL | `allData/CVL/allCrops_preprocess/` |
| Norwegian | `allData/wordStylist/allCrops_preprocess_norwegian/` (GT `allCrops_preprocess_norwegian_gt/norwegian9000_train_0_All.filter27`) |
| GNHK | see `ca_diff/configGNHK.py` / `gt/gnhk_1.txt` |
| Synthetic outputs | `allData/syntheticData/train/icdar2025/` |
