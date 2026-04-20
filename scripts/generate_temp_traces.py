#!/usr/bin/env python3
"""
Generate temperature-scaled traces for MDRE bridge distributions.
Generates from both Qwen3.5-4B and Gemma-4-E4B-it at T=3 and T=6.
Reuses the same problems from Exp 4.
Uses multiprocessing: Qwen on GPUs 0-3, Gemma on GPUs 4-7.
"""

import json, torch, random, os, sys
import numpy as np
from pathlib import Path
from multiprocessing import Process, set_start_method
from transformers import AutoTokenizer, AutoModelForCausalLM

SEED = 42
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
OUT_DIR = Path.home() / "density-ratio-exp-8" / "data"
OUT_DIR.mkdir(parents=True, exist_ok=True)
TMP_DIR = OUT_DIR / "tmp"
TMP_DIR.mkdir(parents=True, exist_ok=True)

TEMPERATURES = [3.0, 6.0]
TRACES_PER_PROBLEM = 2
MAX_NEW_TOKENS = 2048

MODELS = {
    "qwen3": "Qwen/Qwen3.5-4B",
    "gemma4": "google/gemma-4-E4B-it",
}


def extract_problems(data_dir):
    """Extract unique problems from all Exp 4 data files."""
    problems = {}
    for fname in ["train.jsonl", "test_math.jsonl", "test_coding.jsonl", "test_general.jsonl"]:
        fpath = data_dir / fname
        if fpath.exists():
            with open(fpath) as f:
                for line in f:
                    d = json.loads(line)
                    pid = d["problem_id"]
                    if pid not in problems:
                        problems[pid] = {
                            "problem_id": pid,
                            "problem": d["problem"],
                            "domain": d.get("domain", "math"),
                            "split": d.get("split", "train"),
                        }
    return list(problems.values())


def format_prompt(problem_text, domain):
    if domain == "coding":
        return f"Solve the following coding problem step by step, showing your reasoning before writing code:\n\n{problem_text}"
    else:
        return f"Solve the following problem step by step, showing all your reasoning:\n\n{problem_text}"


def worker_generate(gpu_id, model_key, model_name, problems, temperatures, output_file):
    """Worker process: load model on one GPU, generate traces at all temperatures."""
    random.seed(SEED + gpu_id)
    torch.manual_seed(SEED + gpu_id)
    device = f"cuda:{gpu_id}"
    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)

    print(f"[GPU {gpu_id}] Loading {model_key}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, trust_remote_code=True).to("cuda:0")
    model.eval()
    print(f"[GPU {gpu_id}] {model_key} loaded. Generating {len(problems)} problems x {len(temperatures)} temps.", flush=True)

    results = []
    count = 0
    for prob in problems:
        prompt = format_prompt(prob["problem"], prob["domain"])

        if model_key == "gemma4":
            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        else:
            messages = [{"role": "user", "content": prompt}]
            input_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True)

        inputs = tokenizer(input_text, return_tensors="pt").to("cuda:0")

        for temp in temperatures:
            for rep in range(TRACES_PER_PROBLEM):
                try:
                    with torch.no_grad():
                        outputs = model.generate(
                            **inputs,
                            max_new_tokens=MAX_NEW_TOKENS,
                            temperature=temp,
                            do_sample=True,
                            top_p=1.0,
                            top_k=0,
                        )
                    generated = outputs[0][inputs["input_ids"].shape[1]:]
                    trace = tokenizer.decode(generated, skip_special_tokens=True)

                    if model_key == "gemma4" and trace.startswith("<|channel>thought\n"):
                        trace = trace[len("<|channel>thought\n"):]

                    results.append({
                        "problem_id": prob["problem_id"],
                        "problem": prob["problem"],
                        "trace": trace,
                        "model": model_key,
                        "temperature": temp,
                        "domain": prob["domain"],
                        "split": prob["split"],
                        "num_tokens": len(generated),
                    })
                except Exception as e:
                    print(f"[GPU {gpu_id}] ERROR {prob['problem_id']} T={temp}: {e}", flush=True)
                    results.append({
                        "problem_id": prob["problem_id"],
                        "problem": prob["problem"],
                        "trace": f"[ERROR: {e}]",
                        "model": model_key,
                        "temperature": temp,
                        "domain": prob["domain"],
                        "split": prob["split"],
                        "num_tokens": 0,
                    })

                count += 1
                if count % 10 == 0:
                    print(f"[GPU {gpu_id}] {model_key}: {count}/{len(problems)*len(temperatures)*TRACES_PER_PROBLEM} traces", flush=True)

    with open(output_file, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"[GPU {gpu_id}] Done. Wrote {len(results)} traces to {output_file}", flush=True)


def main():
    problems = extract_problems(SRC_DATA_DIR)
    print(f"Found {len(problems)} unique problems from Exp 4")

    # Split problems across GPUs: 4 GPUs per model
    random.seed(SEED)
    random.shuffle(problems)

    qwen_gpus = [0, 1, 2, 3]
    gemma_gpus = [4, 5, 6, 7]

    # Split problems into chunks for each GPU
    def split_list(lst, n):
        k, m = divmod(len(lst), n)
        return [lst[i*k+min(i,m):(i+1)*k+min(i+1,m)] for i in range(n)]

    qwen_chunks = split_list(problems, len(qwen_gpus))
    gemma_chunks = split_list(problems, len(gemma_gpus))

    processes = []
    for i, gpu_id in enumerate(qwen_gpus):
        if not qwen_chunks[i]:
            continue
        p = Process(target=worker_generate, args=(
            gpu_id, "qwen3", MODELS["qwen3"], qwen_chunks[i], TEMPERATURES,
            str(TMP_DIR / f"qwen3_gpu{gpu_id}.jsonl")))
        p.start()
        processes.append(("qwen3", gpu_id, p))
        print(f"Started Qwen worker on GPU {gpu_id}: {len(qwen_chunks[i])} problems")

    for i, gpu_id in enumerate(gemma_gpus):
        if not gemma_chunks[i]:
            continue
        p = Process(target=worker_generate, args=(
            gpu_id, "gemma4", MODELS["gemma4"], gemma_chunks[i], TEMPERATURES,
            str(TMP_DIR / f"gemma4_gpu{gpu_id}.jsonl")))
        p.start()
        processes.append(("gemma4", gpu_id, p))
        print(f"Started Gemma worker on GPU {gpu_id}: {len(gemma_chunks[i])} problems")

    for model_key, gpu_id, p in processes:
        p.join()
        print(f"{model_key} GPU {gpu_id} finished (exit code {p.exitcode})")

    # Merge results
    print("\nMerging results...")
    for model_key in ["qwen3", "gemma4"]:
        for temp in TEMPERATURES:
            all_traces = []
            for tmp_file in TMP_DIR.glob(f"{model_key}_gpu*.jsonl"):
                with open(tmp_file) as f:
                    for line in f:
                        d = json.loads(line)
                        if d["temperature"] == temp:
                            all_traces.append(d)
            out_file = OUT_DIR / f"traces_{model_key}_T{temp}.jsonl"
            with open(out_file, "w") as f:
                for t in all_traces:
                    f.write(json.dumps(t) + "\n")
            print(f"  {model_key} T={temp}: {len(all_traces)} traces -> {out_file}")

    print("\nDone generating temperature-scaled traces!")


if __name__ == "__main__":
    set_start_method("spawn", force=True)
    main()
