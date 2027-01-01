#!/bin/bash
#SBATCH -A phd
#SBATCH -p h100
#SBATCH -w hpc11
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=150G
#SBATCH -t 10-00:00:00
#SBATCH -J od_cvl_2k_1g
#SBATCH -o /cluster/datastore/aniketag/cvl_training/onedm/logs/full_%j.out
# One-DM-CVL continuation 1000 -> 2000 epochs on ONE H100 (2026-10-05, user: "use other free gpu for One-DM-CVL continuation";
# the 2-GPU job 50487 could not start because another user took one of hpc11's two H100s).
# USER DECISION 2026-10-05: batch 256 on the single GPU, NO accumulation (global batch 256; epochs 1-1000 used 512), lr 1e-4, AdamW.
# (256/GPU used 42.6 GB; 512 in one pass would not fit in 80 GB.)
# Resumes from runs/full/resume.pt (epoch 1000). Self-chaining to this same 1-GPU script.
source /cluster/datastore/aniketag/cvl_training/onedm/scripts/env.sh
R=$W/runs/full
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True CVL_ACCUM=1
if [ -f $R/DONE ] && [ ! -d $R/model/ep1000_final ]; then
  mkdir -p $R/model/ep1000_final && cp -p $R/model/latest-ckpt.pt $R/model/latest-epoch.txt $R/resume.pt $R/model/ep1000_final/ \
    && mv $R/DONE $R/DONE_ep1000 && echo "epoch-1000 checkpoint saved to model/ep1000_final, continuing to 2000"
fi
if [ -f $R/DONE ]; then echo "training already DONE (2000)"; exit 0; fi
NEXT=$(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID $W/scripts/train_full_2000_1gpu.sbatch)
echo "queued successor job $NEXT"; echo "$SLURM_JOB_ID -> $NEXT (1 GPU, batch 256)  $(date)" >> $W/logs/chain.txt
gpu_health || { echo "GPU health check FAILED"; exit 1; }
cd $W/code
E0=$(cat $R/epoch_log.csv 2>/dev/null | wc -l)
$P -m torch.distributed.run --nproc_per_node=1 --master_port=29523 train.py --cfg configs/CVL64_scratch_2000.yml \
   --feat_model data/RN18_class_10400.pth --stable_dif_path $SD --run_dir $R --resume_every 2
rc=$?
echo "train.py exit code $rc  $(date)"
E1=$(cat $R/epoch_log.csv 2>/dev/null | wc -l)
if [ -f $R/DONE ]; then scancel $NEXT; echo "DONE -> cancelled successor $NEXT";
elif [ "$E1" -le "$((E0+1))" ]; then scancel $NEXT; echo "no progress ($E0 -> $E1 epochs): chain stopped, cancelled $NEXT"; fi
