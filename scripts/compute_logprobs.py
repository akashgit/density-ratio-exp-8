#!/usr/bin/env python3
"""
Compute cross-model logprobs at multiple temperatures for all traces.
For each trace, compute log p(trace | prompt) under both models at T=1, T=3, T=6.
"""

import json, torch, os
import numpy as np
from pathlib import Path
from transformers import AutoTokenizer, AutoModelForCausalLM

SEED = 42
torch.manual_seed(SEED)

DATA_DIR = Path.home() / "density-ratio-exp-8" / "data"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"

MODELS = {
    "qwen3": "Qwen/Qwen3.5-4B",
    "gemma4": "google/gemma-4-E4B-it",
}

TEMPERATURES = [1.0, 3.0, 6.0]
MAX_LENGTH = 2048


def compute_logprob_at_temperature(model, tokenizer, prompt_text, trace_text, temperature, device):
    """Compute log p_T(trace | prompt) = sum_t log_softmax(logits_t / T)[x_t]"""
    full_text = prompt_text + trace_text
    full_enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH).to(device)
    prompt_enc = tokenizer(prompt_text, return_tensors="pt", truncation=True, max_length=MAX_LENGTH)
    prompt_len = prompt_enc["input_ids"].shape[1]

    with torch.no_grad():
        outputs = model(**full_enc)
        logits = outputs.logits.float()

    scaled_logits = logits / temperature
    log_probs = torch.log_softmax(scaled_logits, dim=-1)

    input_ids = full_enc["input_ids"][0]
    total_logprob = 0.0
    n_tokens = 0
    for t in range(prompt_len, len(input_ids) - 1):
        next_token = input_ids[t + 1]
        total_logprob += log_probs[0, t, next_token].item()
        n_tokens += 1

    return total_logprob, n_tokens


def format_prompt_for_model(problem_text, domain, model_key, tokenizer):
    if domain == "coding":
        user_msg = f"Solve the following coding problem step by step, showing your reasoning before writing code:\n\n{problem_text}"
    else:
        user_msg = f"Solve the following problem step by step, showing all your reasoning:\n\n{problem_text}"

    messages = [{"role": "user", "content": user_msg}]
    if model_key == "gemma4":
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
    else:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True)


def main():
    gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    dev_q = "cuda:0"
    dev_g = f"cuda:{min(1, len(gpus)-1)}"
    print(f"Devices: qwen={dev_q}, gemma={dev_g}")

    # Load ALL traces: Exp 4 originals (T=1) + new temperature-scaled ones
    all_traces = []

    for fname in ["train.jsonl", "test_math.jsonl", "test_coding.jsonl", "test_general.jsonl"]:
        fpath = SRC_DATA_DIR / fname
        if fpath.exists():
            with open(fpath) as f:
                for line in f:
                    d = json.loads(line)
                    if not d["trace"].startswith("[ERROR"):
                        d["temperature"] = 1.0
                        all_traces.append(d)

    for fname in DATA_DIR.glob("traces_*.jsonl"):
        with open(fname) as f:
            for line in f:
                d = json.loads(line)
                if not d["trace"].startswith("[ERROR"):
                    all_traces.append(d)

    print(f"Total traces to process: {len(all_traces)}")

    # Load both models
    print("Loading Qwen3.5-4B...")
    tok_q = AutoTokenizer.from_pretrained(MODELS["qwen3"], trust_remote_code=True)
    if tok_q.pad_token is None:
        tok_q.pad_token = tok_q.eos_token
    model_q = AutoModelForCausalLM.from_pretrained(
        MODELS["qwen3"], torch_dtype=torch.bfloat16, trust_remote_code=True).to(dev_q)
    model_q.eval()

    print("Loading Gemma-4-E4B-it...")
    tok_g = AutoTokenizer.from_pretrained(MODELS["gemma4"])
    model_g = AutoModelForCausalLM.from_pretrained(
        MODELS["gemma4"], torch_dtype=torch.bfloat16).to(dev_g)
    model_g.eval()

    for i, trace_data in enumerate(all_traces):
        prompt_q = format_prompt_for_model(trace_data["problem"], trace_data["domain"], "qwen3", tok_q)
        prompt_g = format_prompt_for_model(trace_data["problem"], trace_data["domain"], "gemma4", tok_g)

        for temp in TEMPERATURES:
            lp_q, n_q = compute_logprob_at_temperature(model_q, tok_q, prompt_q, trace_data["trace"], temp, dev_q)
            lp_g, n_g = compute_logprob_at_temperature(model_g, tok_g, prompt_g, trace_data["trace"], temp, dev_g)

            trace_data[f"logprob_qwen3_T{temp}"] = round(lp_q, 4)
            trace_data[f"logprob_gemma4_T{temp}"] = round(lp_g, 4)
            trace_data[f"ntok_qwen3_T{temp}"] = n_q
            trace_data[f"ntok_gemma4_T{temp}"] = n_g

        if (i + 1) % 20 == 0:
            print(f"  {i+1}/{len(all_traces)}")

    # Compute true density ratios at each temperature
    for trace_data in all_traces:
        for temp in TEMPERATURES:
            qk = f"logprob_qwen3_T{temp}"
            gk = f"logprob_gemma4_T{temp}"
            if qk in trace_data and gk in trace_data:
                trace_data[f"true_ratio_T{temp}"] = round(trace_data[qk] - trace_data[gk], 4)

    out_file = DATA_DIR / "all_traces_with_logprobs.jsonl"
    with open(out_file, "w") as f:
        for t in all_traces:
            f.write(json.dumps(t) + "\n")
    print(f"\nSaved {len(all_traces)} traces with logprobs to {out_file}")

    from collections import Counter
    by_class = Counter()
    for t in all_traces:
        by_class[f"{t['model']}_T{t['temperature']}"] += 1
    print("\n--- Summary ---")
    for k, v in sorted(by_class.items()):
        print(f"  {k}: {v} traces")


if __name__ == "__main__":
    main()
