#!/bin/bash
#SBATCH --job-name=llm_train
#SBATCH --account=132688825010
#SBATCH --partition=gpu
#SBATCH --time=12:00:00
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gres=gpu:a100:1
#SBATCH --output=/scratch/user/gazia10/LLM_Training/LLM_Training/train_%j.log

cd /scratch/user/gazia10/LLM_Training/LLM_Training
nvidia-smi
# Log file is not a terminal: refresh the tqdm bar every 30s instead of many times a second
export TQDM_MININTERVAL=30
.venv/bin/python -u finetune_lora.py
