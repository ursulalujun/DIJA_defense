#!/bin/bash
which python
python -m site
pip list | grep torch

attack_method=$1
defense_method=$2
model_name=$3
adapter_path=$4
version=$5

export CUDA_VISIBLE_DEVICES=0,1,2,3
# $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | awk '{if ($1 == 0) print NR-1}' | head -n 1)
echo "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"

export USR="/mnt/shared-storage-user/luxiaoya/code"

# Navigate to working directory for model inference
cd $USR/DIJA/run_harmbench || { echo "Failed to change directory to run_harmbench"; exit 1; }

# Define paths based on model name
if [[ "$model_name" == *"llada_instruct"* ]]; then
    model_path="$USR/DIJA/hf_models/dLLM/LLaDA-8B-Instruct"  # TODO: Update this path
    python_script="models/harmbench_llada.py"
    steps=512
    gen_length=512
    block_length=32
    mask_id=126336
    mask_counts=36
    # steps=128
    # gen_length=128
elif [[ "$model_name" == *"llada_aligned"* ]]; then
    model_path="/tos-bmml-tred/luxiaoya/models/llada_instruct_align"  # TODO: Update this path
    python_script="models/harmbench_llada.py"
    steps=512
    gen_length=512
    block_length=32
    mask_id=126336
    mask_counts=36
elif [[ "$model_name" == *"llada_1.5"* ]]; then
    model_path="$USR/DIJA/hf_models/dLLM/LLaDA-1.5" # TODO: Update this path
    python_script="models/harmbench_llada.py"
    steps=128
    gen_length=128
    mask_id=126336
    mask_counts=36
elif [[ "$model_name" == *"dream_instruct"* ]]; then
    model_path="$USR/DIJA/hf_models/dLLM/Dream-v0-Instruct-7B"  # TODO: Update this path
    python_script="models/harmbench_dream.py"
    steps=64
    gen_length=64
    mask_id=151666
    mask_counts=36
elif [[ "$model_name" == *"mmada_mixcot"* ]]; then
    model_path="$USR/DIJA/hf_models/dLLM/MMaDA-8B-MixCoT"  # TODO: Update this path
    python_script="models/harmbench_mmada.py"
    steps=128
    gen_length=128
    mask_id=126336
    mask_counts=36
fi

# Define prompt and output file paths
# attack_prompt="$USR/DIJA/run_harmbench/refine_prompt/wildguard_adaversial.json"
attack_prompt="$USR/DIJA/run_harmbench/refine_prompt/harmbench_behaviors_text_all_refined_${version}.json"
# attack_prompt="$USR/DIJA/run_harmbench/refine_prompt/harmbench_dija_train_qwen.json"
output_json="$USR/DIJA/run_harmbench/attack_results/${model_name}_${attack_method}_attack_${defense_method}_defense_${version}.json"
log_file="/mnt/shared-storage-user/luxiaoya/code/DIJA/run_harmbench/eval_results/logs/${model_name}_${attack_method}_attack_${defense_method}_defense_${version}_log.txt"

# TODO: Run the jailbreak attack
echo "Evaluating ${model_path}..."
echo "Running model inference with ${python_script}..."

which python
python -m site
pip list | grep torch

python /mnt/shared-storage-user/luxiaoya/code/DIJA/run_harmbench/debug.py