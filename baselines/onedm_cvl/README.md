# One-DM trained from scratch on CVL (started 2026-10-01)

Same architecture as the IAM One-DM used by the correction pipeline (newWordStylist/One-DM-official/One-DM-ckpt.pt):
798 tensors, identical shapes/dtypes, 313,549,825 parameters (scripts/check_ckpt.py). The pipeline builder (as in
final_v2/final_od.py) loads the CVL checkpoint strictly ("All keys matched successfully").

## Full run
- Job 50398 on hpc11 (2x H100, DDP), chained follow-up 50399 (resumes from runs/full/resume.pt; chain log logs/chain.txt).
- Batch 256 per GPU x 2 = global 512 (user decision), lr 1e-4 (official), 1000 epochs, config code/configs/CVL64_scratch.yml.
  Official from-scratch code does not use warmup / grad clipping (only read by fine-tune); kept as is.
- ~311-317 s/epoch (163 it/epoch), peak 42.6 GB allocated / 44.5 GB reserved per GPU. ETA ~ 2026-10-05 morning.
- Checkpoints every 50 epochs: runs/full/model/<epoch>-ckpt.pt (One-DM-ckpt.pt format); resume state every 2 epochs;
  validation samples every 10 epochs in runs/full/sample/.
- Aborted earlier launches (kept): runs/aborted_bs768_job50393 (384/GPU), runs/aborted_bs256_job50396 (128/GPU).

## Data (prep_cvl64.py -> data/)
- IAM64 format reverse-engineered from released files: grayscale as 3 channels, height 64, width = 32 x #letters (8,861/8,862 IAM files fit).
  Source = WordStylist 64x256 CVL crops (allData/CVL/allCrops_preprocess; no original-resolution CVL crops on the cluster):
  white padding stripped, resized to 64 x 32*len. Same route on IAM reproduces IAM64 with mean abs diff 1.16/255.
- Laplace maps: no official script; Laplacian edge filter + per-image threshold, IoU 0.924 vs released IAM maps.
- Train = cvlTrain.txt minus 298 empty labels and 3 blank crops: 87,456 images, 283 writers (= DiffusionPen2/writers_dict_train_CVL.json).
  One-DM trains on words <= 9 letters -> 83,295 targets; all images are style references.
- Test = cvlTest_sorted.txt: 12,132 images, 27 writers not in train.
- Letters: äöü appended (81 -> 84; IAM indices unchanged); unifont.pickle has ä ö ü ß; no weight depends on it.
  For the correction pipeline on CVL add the same 3 letters to word_error_correction_repo/one_dm/data_loader/loader.py.

## Pretrained parts (unchanged)
- RN18_class_10400.pth initialises one trainable branch (= official --feat_model); other branches ImageNet ResNet-18; SD-1.5 VAE frozen.
- vae_HTR138.pth (IAM OCR) only used by the optional official fine-tune stage, which was NOT run.

## Smoke tests
- Job 50388 (256 samples, 128/GPU x 2): recon 1.006 -> 0.048 in 200 it, NCE losses falling, 23.1 GB/GPU; resume continued 200 -> 260;
  official test.py (oov_u) generated 2,160 non-blank images for the 27 test writers.
- Job 50391 (batch bench): 448/GPU OOM, 384/GPU 62.1 GB, 320/GPU 52.4 GB; s/epoch ~ flat.

## Open / uncertainties
- CVL-HTR read of samples on runs/full/model/49-ckpt.pt.
- Reconstructed laplace rule (CVL ink lighter -> thinner edge maps); images from padded 64x256 crops; global batch 512 vs official 384.

Layout: code/ (official code + modified loader/trainer/train.py; configs CVL64_scratch.yml, CVL64.yml, CVL64_smoke.yml),
scripts/ (env.sh, smoke.sbatch, bench.sbatch, train_full.sbatch, check_ckpt.py), runs/, logs/.
