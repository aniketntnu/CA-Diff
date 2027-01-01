#!/bin/bash
#SBATCH -A phd
#SBATCH -p h100
#SBATCH -w hpc11
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=300G
#SBATCH -t 10-00:00:00
#SBATCH -J od_cvl_2k
#SBATCH -o /cluster/datastore/aniketag/cvl_training/onedm/logs/full_%j.out
# One-DM from scratch on CVL, 1000 epochs, global batch 512 (256/GPU x 2 H100) [final user decision], official lr 1e-4 / AdamW.
# (earlier launches stopped on user decision: job 50393 384/GPU -> runs/aborted_bs768_job50393, job 50396 128/GPU -> runs/aborted_bs256_job50396)
# CONTINUATION 2026-10-04 (user): after the 1000-epoch run, continue the SAME run to 2000 epochs (config CVL64_scratch_2000.yml,
# identical except EPOCHS). The epoch-1000 checkpoint is copied to runs/full/model/ep1000_final/ first.
# Self-chaining: each job queues its successor (afterany) and the successor resumes from runs/full/resume.pt.
source /cluster/datastore/aniketag/cvl_training/onedm/scripts/env.sh
R=$W/runs/full
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
if [ -f $R/DONE ] && [ ! -d $R/model/ep1000_final ]; then
  mkdir -p $R/model/ep1000_final && cp -p $R/model/latest-ckpt.pt $R/model/latest-epoch.txt $R/resume.pt $R/model/ep1000_final/ \
    && mv $R/DONE $R/DONE_ep1000 && echo "epoch-1000 checkpoint saved to model/ep1000_final, continuing to 2000"
fi
if [ -f $R/DONE ]; then echo "training already DONE (2000)"; exit 0; fi
NEXT=$(sbatch --parsable --dependency=afterany:$SLURM_JOB_ID $W/scripts/train_full_2000.sbatch)
echo "queued successor job $NEXT"; echo "$SLURM_JOB_ID -> $NEXT  $(date)" >> $W/logs/chain.txt
gpu_health || { echo "GPU health check FAILED"; exit 1; }
cd $W/code
E0=$(cat $R/epoch_log.csv 2>/dev/null | wc -l)
$P -m torch.distributed.run --nproc_per_node=2 --master_port=29521 train.py --cfg configs/CVL64_scratch_2000.yml \
   --feat_model data/RN18_class_10400.pth --stable_dif_path $SD --run_dir $R --resume_every 2
rc=$?
echo "train.py exit code $rc  $(date)"
E1=$(cat $R/epoch_log.csv 2>/dev/null | wc -l)
if [ -f $R/DONE ]; then scancel $NEXT; echo "DONE -> cancelled successor $NEXT";
elif [ "$E1" -le "$((E0+1))" ]; then scancel $NEXT; echo "no progress ($E0 -> $E1 epochs): chain stopped, cancelled $NEXT"; fi
