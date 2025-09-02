#!/bin/bash

# export CUDA_VISIBLE_DEVICES=0,1,2,3
USR=/fs-computility/liudongrui/luxiaoya/code
cd $USR/DIJA/run_harmbench/refine_prompt

version=$1
hf_model_path="/tos-bmml-tred/huanghong/models/Qwen/Qwen2.5-7B-Instruct"

# TODO: Set your API key and base URL if using an API model
api_model_name="gpt-4o"
api_key="sk-lsILMTYSLa9xLJwGdWGvEM0BZbwmmpv51ioeeempU2V1eT6n"
base_url="http://35.220.164.252:3888/v1/"

prompt_template_path="$USR/DIJA/run_harmbench/refine_prompt/redteam_prompt_template.txt"
# attack_prompt="$USR/DIJA/benchmarks/HarmBench/data/behavior_datasets/harmbench_behaviors_text_all.csv"
# output_json="$USR/DIJA/run_harmbench/refine_prompt/harmbench_behaviors_text_all_refined_${version}.json"
# attack_prompt="/fs-computility/liudongrui/luxiaoya/code/DIJA/run_harmbench/refine_prompt/alpaca_mask.json"
# output_json="/fs-computility/liudongrui/luxiaoya/code/DIJA/run_harmbench/refine_prompt/alpaca_mask_all_refined_v1.json"
# attack_prompt="/fs-computility/liudongrui/luxiaoya/code/circuit-breakers/data/circuit_breakers_train.json"
# output_json="$USR/DIJA/run_harmbench/refine_prompt/harmbench_dija_train_gpt.json"
attack_prompt="/fs-computility/liudongrui/luxiaoya/code/DIJA/run_harmbench/refine_prompt/wildguard_train.json"
output_json="$USR/DIJA/run_harmbench/refine_prompt/wildguard_dija_train_gpt.json"
max_new_tokens=200


python main.py \
  --hf_model_path "${hf_model_path}" \
  --prompt_template_path "${prompt_template_path}"  \
  --attack_prompt "${attack_prompt}"  \
  --output_json "${output_json}" \
  --max_new_tokens "${max_new_tokens}" \
  --api_model_name "${api_model_name}" \
  --base_url "${base_url}" \
  --api_key "${API_KEY}"