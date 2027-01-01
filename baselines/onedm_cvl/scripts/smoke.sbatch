#!/bin/bash
#SBATCH -A phd
#SBATCH -p h100
#SBATCH -w hpc11
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH -t 3:00:00
#SBATCH -J od_cvl_smoke
#SBATCH -o /cluster/datastore/aniketag/cvl_training/onedm/logs/smoke_%j.out
set -e
source /cluster/datastore/aniketag/cvl_training/onedm/scripts/env.sh
gpu_health
cd $W/code
R=$W/runs/smoke
export ONEDM_MAX_SAMPLES=256
echo "=== phase A: 200 epochs (1 iter each, global batch 256) from scratch"
$P -m torch.distributed.run --nproc_per_node=2 --master_port=29511 train.py --cfg configs/CVL64_smoke.yml \
   --feat_model data/RN18_class_10400.pth --stable_dif_path $SD --run_dir $R --resume_every 100
cp $R/epoch_log.csv $R/epoch_log_phaseA.csv
echo "=== phase B: resume to 260 epochs"
sed 's/EPOCHS: 200/EPOCHS: 260/' configs/CVL64_smoke.yml > configs/CVL64_smoke_resume.yml
$P -m torch.distributed.run --nproc_per_node=2 --master_port=29511 train.py --cfg configs/CVL64_smoke_resume.yml \
   --feat_model data/RN18_class_10400.pth --stable_dif_path $SD --run_dir $R --resume_every 100
echo "=== official test.py sampling (oov_u, CVL test writers) with the smoke snapshot"
$P -m torch.distributed.run --nproc_per_node=2 --master_port=29512 test.py --cfg configs/CVL64.yml \
   --one_dm $R/model/199-ckpt.pt --generate_type oov_u --dir $R/Generated --stable_dif_path $SD
echo "=== checks"
$P $W/scripts/check_ckpt.py $R/model/199-ckpt.pt $R/Generated/oov_u
echo SMOKE_DONE
