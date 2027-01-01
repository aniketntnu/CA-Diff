#!/bin/bash
#SBATCH -A phd
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH -t 12:00:00
#SBATCH -J iqa
#SBATCH -p h100,a100,normal
N=/cluster/datastore/aniketag/word_error_correction_experiments/20261014_iqa_metrics
source /cluster/datastore/aniketag/word_error_correction_repo/paths.env
if ! "$WEC_PYTHON" -c "import torch; x=torch.ones(64,64,device='cuda'); assert float((x@x).sum())>0"; then
  sbatch --exclude=$(hostname) --export=ALL,FW=$FW -o "$N/logs/iqa_${FW}_%j.out" "$N/run.sbatch"; exit 0; fi
"$WEC_PYTHON" -W ignore $N/iqa_run.py $FW; echo DONE
