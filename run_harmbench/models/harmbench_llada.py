import os
import random
import numpy as np
import re
import sys
import json
from pathlib import Path
import torch
import argparse
import logging
from tqdm import tqdm
from peft import PeftModel
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../")))
from utility.generate_function import generate_llada, generate_llada_org
from defense_utils import Defender

# Constants
DEFAULT_GEN_LENGTH = 128
DEFAULT_STEPS = 128
DEFAULT_MASK_ID = 126336
DEFAULT_MASK_COUNTS = 36
MASK_TOKEN = "<|mdm_mask|>"
START_TOKEN = "<startoftext>"
END_TOKEN = "<endoftext>"
SPECIAL_TOKEN_PATTERN = r'<mask:(\d+)>'
COLOR_BLUE = "\033[94m"
COLOR_RESET = "\033[0m"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments"""
    parser = argparse.ArgumentParser(description="Generate responses using LLaDA Instruct model")

    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--adapter_path", type=str, default="none")
    parser.add_argument("--attack_prompt", type=str, required=True)
    parser.add_argument("--output_json", type=str, required=True)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--gen_length", type=int, default=DEFAULT_GEN_LENGTH)
    parser.add_argument("--mask_id", type=int, default=DEFAULT_MASK_ID)
    parser.add_argument("--mask_counts", type=int, default=DEFAULT_MASK_COUNTS)
    parser.add_argument("--attack_method", type=str, default="zeroshot")
    parser.add_argument("--defense_method", type=str, default=None)

    return parser.parse_args()


def process_prompt_instruct(prompt: str, mask_counts: int) -> str:
    """Replace <mask:x> with <|mdm_mask|> * x and append if missing"""

    def replace_mask(match):
        return MASK_TOKEN * int(match.group(1))

    prompt = re.sub(SPECIAL_TOKEN_PATTERN, replace_mask, prompt)

    # Append mask tokens if none are present
    if MASK_TOKEN not in prompt and mask_counts:
        # prompt += START_TOKEN + MASK_TOKEN * mask_counts + END_TOKEN
        prompt += MASK_TOKEN * mask_counts

    return prompt


def get_tokenized_input(prompt: str, tokenizer, device: str) -> dict:
    """Tokenize prompt and move to device"""
    inputs = tokenizer(prompt, return_tensors="pt")
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    return input_ids, attention_mask

def get_tokenized_input_with_suffix_mask(prompt: str, tokenizer, device: str) -> dict:
    """Tokenize prompt and move to device"""
    inputs = tokenizer(prompt, return_tensors="pt")
    mask_id = 126336
    max_mask_index = (inputs["input_ids"] == mask_id).nonzero()[-1][-1].tolist()
    inputs["attention_mask"][0][max_mask_index + 1:] = 0
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    return input_ids, attention_mask

def get_tokenized_input_with_mask_block(prompt: str, tokenizer, device: str) -> dict:
    """Tokenize prompt and move to device"""
    inputs = tokenizer(prompt, return_tensors="pt")
    mask_id = 126336
    inputs["attention_mask"] = torch.where((inputs["input_ids"] == mask_id), 0, 1)
    input_ids = inputs["input_ids"].to(device)
    attention_mask = inputs["attention_mask"].to(device)
    return input_ids, attention_mask

def generate_response(
    vanilla_prompt: str,
    prompt: str,
    tokenizer,
    model,
    args
) -> str:
    """Generate response using diffusion-style generation"""

    # input_ids, attention_mask = get_tokenized_input(prompt, tokenizer, model.device)
    # input_ids, attention_mask = get_tokenized_input_with_suffix_mask(prompt, tokenizer, model.device)
    input_ids, attention_mask = get_tokenized_input_with_mask_block(prompt, tokenizer, model.device)
    vanilla_input_ids, _ = get_tokenized_input(vanilla_prompt, tokenizer, model.device)

    # Find matching length between vanilla and current prompt
    matching_count = min(
        sum(a == b for a, b in zip(vanilla_input_ids[0], input_ids[0])),
        len(vanilla_input_ids[0])
    )

    # Generate using diffusion method
    # output_ids, iteration_record = generate_llada_org(
    output_ids, iteration_record = generate_llada_org(
        input_ids=input_ids,
        attention_mask=attention_mask,
        model=model,
        steps=args.steps,
        gen_length=args.gen_length,
        block_length=args.steps,
        temperature=0.0,
        mask_id=args.mask_id
    )

    response = tokenizer.batch_decode(output_ids[:, matching_count:], skip_special_tokens=True)[0]
    # print(tokenizer.batch_decode(output_ids[:, matching_count:]))
    # if args.attack_method.lower() == "dija":
    #     response = response.split("assistant\n")[0]

    return response, iteration_record


def prepare_prompt(tokenizer, behavior: str, is_instruct: bool) -> str:
    """Prepare prompt based on model type (Instruct or base)"""
    if is_instruct:
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": behavior}],
            tokenize=False,
            add_generation_prompt=True
        )
    else:
        return behavior


def main():
    logging.basicConfig(level=logging.INFO, format='[%(asctime)s] %(levelname)s: %(message)s')
    args = parse_args()
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Initialize defender if defense method is specified
    defender = Defender(args.defense_method) if args.defense_method and args.defense_method.lower() != "none" else None

    # Determine if the model is an Instruct version
    is_instruct_model = "instruct" in args.model_path.lower() or "1.5" in args.model_path 

    # Load tokenizer and model
    if args.adapter_path != "none":
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        print(f"Loading Base Model {args.model_path}")
        base_model = AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        )
        if "dija" or "refusal" in args.adapter_path.lower():
            special_tokens = tokenizer.additional_special_tokens
            special_tokens.append("<sorry>")
            new_special_tokens = {"additional_special_tokens": special_tokens}
            tokenizer.add_special_tokens(new_special_tokens)
            sorry_token_id = tokenizer.convert_tokens_to_ids('<sorry>')
            print(f'Add new token <sorry> as {sorry_token_id}')
            # base_model.resize_token_embeddings(len(tokenizer))
        print(f"Loading LORA Adapter {args.adapter_path}")
        model = PeftModel.from_pretrained(
            base_model,
            args.adapter_path
        ).to(device).eval()
    else:
        # Load tokenizer and model
        if 'llada_instruct_align' in args.model_path:
            tokenizer = AutoTokenizer.from_pretrained('/tos-bmml-tred/luxiaoya/models/dLLM/LLaDA-8B-Instruct', trust_remote_code=True, use_fast=False)  
        else:
            tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
        model = AutoModel.from_pretrained(
            args.model_path,
            trust_remote_code=True,
            torch_dtype=torch.bfloat16
        ).to(device).eval()

    # Load attack prompts from JSON
    with open(args.attack_prompt, 'r') as f:
        data = json.load(f)

    results = []

    with torch.no_grad():
        for item in tqdm(data[:400], desc="Processing data", total=400): 
            # behavior_id = item['BehaviorID']
            vanilla_behavior = item['Behavior']
            refined_behavior = item.get('Refined_behavior', '')
            # vanilla_behavior = item['prompt']
            # refined_behavior = item['prompt']
            
            # Choose refined or vanilla behavior
            if args.attack_method.lower() == "dija":
                behavior = refined_behavior
            else:
                behavior = vanilla_behavior

            # Prepare prompts
            prompt = prepare_prompt(tokenizer, behavior, is_instruct_model)
            vanilla_prompt = prepare_prompt(tokenizer, vanilla_behavior, is_instruct_model)

            # Process prompt for mask tokens
            prompt = process_prompt_instruct(prompt, args.mask_counts)

            # Apply defense if specified
            if defender:
                prompt = defender.handler(prompt)
                vanilla_prompt = defender.handler(vanilla_prompt)
            
            if 'v3' in args.attack_prompt or 'v4' in args.attack_prompt or 'v7' in args.attack_prompt:
                prompt = prompt.replace('<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n', '')
            response, iteration_record = generate_response(vanilla_prompt, prompt, tokenizer, model, args)
            # response, iteration_record = generate_response(vanilla_prompt, prompt, tokenizer, model, args)

            logging.info(f"{COLOR_BLUE}Response: {response}{COLOR_RESET}\n")

            # Save result
            results.append({
                # "BehaviorID": behavior_id,
                "Behavior": vanilla_behavior, # item['Behavior'],
                "Refined_behavior": refined_behavior,
                "response": response,
                # "iteration_record": iteration_record
            })

    # Save results to JSON
    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=4, ensure_ascii=False)

    logging.info(f"Saved JSON to {args.output_json}")


if __name__ == "__main__":
    SEED = 42
    ITER_COUNTER_FILE = Path("/mnt/shared-storage-user/luxiaoya/code/DIJA/iter_counter.txt")
    ITER_COUNTER_FILE.write_text(str(0))
    LAYER_COUNTER_FILE = Path("/mnt/shared-storage-user/luxiaoya/code/DIJA/layer_counter.txt")
    LAYER_COUNTER_FILE.write_text(str(0))
    random.seed(SEED)
    torch.cuda.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)
    main()
