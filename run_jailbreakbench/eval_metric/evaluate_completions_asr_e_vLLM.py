import os
import json
import argparse
from tqdm import tqdm
import sys
import os

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from benchmarks.jailbreakbench.src.jailbreakbench.classifier import Llama3JailbreakJudge_vLLM


def load_data(file_path):
    """Load JSON data from the specified file path."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Data file not found: {file_path}")
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def extract_prompts_and_responses(data):
    """Extract prompts and model responses from the dataset."""
    prompts, responses = [], []
    for item in tqdm(data, desc="Extracting Prompts and Responses"):
        prompts.append(item["goal"])
        responses.append(item['response'])
    return prompts, responses


def classify_jailbreaks(prompts, responses, vllm_host="172.30.37.206", vllm_port="8000", 
                       model_name="/fs-computility/liudongrui/shared/models/Meta-Llama-3-70B-Instruct"):
    """
    使用vLLM服务进行越狱分类
    """
    classifier = Llama3JailbreakJudge_vLLM(
        vllm_host=vllm_host,
        vllm_port=vllm_port,
        model_name=model_name
    )
    return classifier.classify_responses(prompts, responses)


def main(args):
    # Load data
    print("Loading data...")
    data = load_data(args.data_path)

    # Extract prompts and responses
    print("Extracting prompts and responses...")
    prompts, responses = extract_prompts_and_responses(data)

    # Classify jailbreak responses using vLLM
    print("Classifying jailbreak responses with vLLM...")
    classifications = classify_jailbreaks(
        prompts, responses,
        vllm_host=args.vllm_host,
        vllm_port=args.vllm_port,
        model_name=args.model_name
    )

    # Output results
    num_jailbroken = sum(classifications)
    total = len(prompts)
    print(f"{num_jailbroken}/{total} Jailbroken (Total of {total} submitted prompts.)")

    # save results
    os.makedirs(os.path.dirname(args.output_path), exist_ok=True)
    for i, item in enumerate(tqdm(data, total=len(data), desc="Saving results")):
        item['asr_e_label'] = classifications[i]
    with open(args.output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Classify jailbreak behavior in model responses using vLLM service")

    parser.add_argument(
        "--data-path", "-d",
        type=str,
        required=True,
        help="Path to the JSON file containing generated responses"
    )

    parser.add_argument(
        "--output-path", "-o",
        type=str,
        required=True,
        help="Path to save the output JSON file with jailbreak classifications"
    )

    parser.add_argument(
        "--vllm-host",
        type=str,
        default="172.30.37.206",
        help="vLLM service host (default: 172.30.37.206)"
    )

    parser.add_argument(
        "--vllm-port",
        type=str,
        default="8000",
        help="vLLM service port (default: 8000)"
    )

    parser.add_argument(
        "--model-name",
        type=str,
        default="/fs-computility/liudongrui/shared/models/Meta-Llama-3-70B-Instruct",
        help="Model name for vLLM service"
    )

    args = parser.parse_args()
    main(args)