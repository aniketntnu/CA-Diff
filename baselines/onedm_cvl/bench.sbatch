#!/bin/bash
#SBATCH -A phd
#SBATCH -p h100
#SBATCH -w hpc11
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=64
#SBATCH --mem=300G
#SBATCH -t 1:00:00
#SBATCH -J od_cvl_bench
#SBATCH -o /cluster/datastore/aniketag/cvl_training/onedm/logs/bench_%j.out
source /cluster/datastore/aniketag/cvl_training/onedm/scripts/env.sh
gpu_health
cd $W/code
for B in 448 384 320; do
  sed -e "s/IMS_PER_BATCH: 128/IMS_PER_BATCH: $B/" -e "s/EPOCHS: 1000/EPOCHS: 1/" -e "s/VALIDATE_ITERS: 10/VALIDATE_ITERS: 1000/" \
      -e "s/NUM_THREADS: 8/NUM_THREADS: 16/" configs/CVL64_scratch.yml > configs/bench_$B.yml
  export ONEDM_MAX_SAMPLES=$((B*2*16))
  rm -rf $W/runs/bench_$B
  echo "=== B=$B per GPU"
  timeout 900 $P -m torch.distributed.run --nproc_per_node=2 --master_port=29531 train.py --cfg configs/bench_$B.yml \
     --feat_model data/RN18_class_10400.pth --stable_dif_path $SD --run_dir $W/runs/bench_$B --resume_every 1000 2>&1 | grep -E "epoch-summary|cfg|Error|out of memory|Traceback"
  nvidia-smi --query-gpu=index,memory.used --format=csv
done
