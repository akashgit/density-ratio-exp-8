#!/usr/bin/env python3
"""
Evaluate Exp 8: MDRE with temperature bridges.
Compares MDRE (h_0 - h_5) vs Exp 7 NCE on symmetry and accuracy.
"""

import json, random
import numpy as np
from pathlib import Path
from collections import defaultdict, Counter

import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from peft import PeftModel
from scipy.stats import pearsonr, spearmanr, linregress
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"
DATA_DIR = Path.home() / "density-ratio-exp-8" / "data"
SRC_DATA_DIR = Path.home() / "density-ratio-exp-4" / "data"
CHECKPOINT_DIR = Path.home() / "density-ratio-exp-8" / "checkpoints" / "mdre"
RESULTS_DIR = Path.home() / "density-ratio-exp-8" / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

EXP7_CHECKPOINT = Path.home() / "density-ratio-exp-7" / "checkpoints" / "stage2"

NUM_CLASSES = 6
CLASS_NAMES = ["Qwen_T1", "Qwen_T3", "Qwen_T6", "Gemma_T6", "Gemma_T3", "Gemma_T1"]

MAX_LENGTH = 2048
BATCH_SIZE = 8


def load_mdre_model(checkpoint_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=NUM_CLASSES, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, checkpoint_dir).to(device).eval()
    return model, tokenizer


def load_nce_model(checkpoint_dir, device):
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    base = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=1, torch_dtype=torch.bfloat16, trust_remote_code=True)
    base.config.pad_token_id = tokenizer.pad_token_id
    model = PeftModel.from_pretrained(base, checkpoint_dir).to(device).eval()
    return model, tokenizer


def get_logits(model, tokenizer, data, device, n_outputs):
    all_logits = []
    for i in range(0, len(data), BATCH_SIZE):
        batch = data[i:i+BATCH_SIZE]
        encodings = tokenizer(
            [d["trace"] for d in batch], truncation=True, max_length=MAX_LENGTH,
            padding="max_length", return_tensors="pt")
        with torch.no_grad():
            outputs = model(input_ids=encodings["input_ids"].to(device),
                            attention_mask=encodings["attention_mask"].to(device))
            logits = outputs.logits.float().cpu().numpy()
        if n_outputs == 1:
            all_logits.extend(logits.squeeze(-1).tolist())
        else:
            all_logits.extend(logits.tolist())
    return np.array(all_logits)


def main():
    random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    print("\n[1/5] Loading test data (T=1 only)...")
    test_data = []
    for fname in ["test_math.jsonl", "test_coding.jsonl", "test_general.jsonl"]:
        fpath = SRC_DATA_DIR / fname
        if fpath.exists():
            with open(fpath) as f:
                for line in f:
                    d = json.loads(line)
                    if not d["trace"].startswith("[ERROR") and d.get("cond_logprob_gemma4") is not None:
                        d["temperature"] = 1.0
                        test_data.append(d)

    print(f"  Test traces: {len(test_data)}")
    true_ratios = np.array([d.get("true_log_density_ratio",
                                   d.get("cond_logprob_qwen3", 0) - d.get("cond_logprob_gemma4", 0))
                            for d in test_data])
    labels = np.array([1 if d["model"] == "qwen3" else 0 for d in test_data])
    noise_lps = np.array([d.get("cond_logprob_gemma4", 0) for d in test_data])
    domains = [d["domain"] for d in test_data]
    qwen_mask = labels == 1
    gemma_mask = labels == 0

    # ---- MDRE ----
    print("\n[2/5] Evaluating MDRE...")
    mdre_model, mdre_tok = load_mdre_model(CHECKPOINT_DIR, device)
    mdre_logits = get_logits(mdre_model, mdre_tok, test_data, device, NUM_CLASSES)
    mdre_ratio = mdre_logits[:, 0] - mdre_logits[:, 5]

    pr_mdre, _ = pearsonr(true_ratios, mdre_ratio)
    sr_mdre, _ = spearmanr(true_ratios, mdre_ratio)
    sl_mdre = linregress(true_ratios, mdre_ratio)

    qwen_resid_mdre = mdre_ratio[qwen_mask] - (sl_mdre.slope * true_ratios[qwen_mask] + sl_mdre.intercept)
    gemma_resid_mdre = mdre_ratio[gemma_mask] - (sl_mdre.slope * true_ratios[gemma_mask] + sl_mdre.intercept)
    asym_mdre = np.std(gemma_resid_mdre) / max(np.std(qwen_resid_mdre), 1e-6)

    print(f"  r={pr_mdre:.4f}, slope={sl_mdre.slope:.4f}, h_std={np.std(mdre_ratio):.1f}")
    print(f"  Qwen resid_std={np.std(qwen_resid_mdre):.1f}, Gemma resid_std={np.std(gemma_resid_mdre):.1f}, asymmetry={asym_mdre:.2f}x")

    domain_metrics_mdre = {}
    for dom in ["math", "coding", "general"]:
        mask = np.array([d == dom for d in domains])
        if mask.sum() < 5:
            continue
        dom_r, _ = pearsonr(true_ratios[mask], mdre_ratio[mask])
        dom_sl = linregress(true_ratios[mask], mdre_ratio[mask])
        by_prob = defaultdict(lambda: {"qwen": [], "gemma": []})
        for i in np.where(mask)[0]:
            key = "qwen" if labels[i] == 1 else "gemma"
            by_prob[test_data[i]["problem_id"]][key].append(mdre_ratio[i])
        pc, pt = 0, 0
        for pid, tr in by_prob.items():
            for hq in tr["qwen"]:
                for hg in tr["gemma"]:
                    pt += 1
                    if hq > hg:
                        pc += 1
        pair_acc = pc / max(pt, 1)
        domain_metrics_mdre[dom] = {"r": round(float(dom_r), 4), "slope": round(float(dom_sl.slope), 4), "pair_acc": round(float(pair_acc), 4)}
        print(f"    {dom}: r={dom_r:.4f} slope={dom_sl.slope:.4f} pair_acc={pair_acc:.4f}")

    del mdre_model
    torch.cuda.empty_cache()

    # ---- Exp 7 NCE ----
    exp7_ratio = None
    exp7_r, exp7_sl_obj, asym_exp7 = None, None, None
    if EXP7_CHECKPOINT.exists():
        print("\n[3/5] Evaluating Exp 7 NCE...")
        nce_model, nce_tok = load_nce_model(EXP7_CHECKPOINT, device)
        nce_h = get_logits(nce_model, nce_tok, test_data, device, 1)
        exp7_ratio = nce_h - noise_lps

        exp7_r, _ = pearsonr(true_ratios, exp7_ratio)
        exp7_sl_obj = linregress(true_ratios, exp7_ratio)

        exp7_qwen_resid = exp7_ratio[qwen_mask] - (exp7_sl_obj.slope * true_ratios[qwen_mask] + exp7_sl_obj.intercept)
        exp7_gemma_resid = exp7_ratio[gemma_mask] - (exp7_sl_obj.slope * true_ratios[gemma_mask] + exp7_sl_obj.intercept)
        asym_exp7 = np.std(exp7_gemma_resid) / max(np.std(exp7_qwen_resid), 1e-6)

        print(f"  r={exp7_r:.4f}, slope={exp7_sl_obj.slope:.4f}")
        print(f"  Qwen resid_std={np.std(exp7_qwen_resid):.1f}, Gemma resid_std={np.std(exp7_gemma_resid):.1f}, asymmetry={asym_exp7:.2f}x")

        del nce_model
        torch.cuda.empty_cache()

    # ---- Plots ----
    print("\n[4/5] Generating plots...")
    n_plots = 2 if exp7_ratio is not None else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(8 * n_plots, 7))
    if n_plots == 1:
        axes = [axes]

    ax = axes[0]
    ax.scatter(true_ratios[qwen_mask], mdre_ratio[qwen_mask], alpha=0.4, s=15, c='tab:blue', label='Qwen3')
    ax.scatter(true_ratios[gemma_mask], mdre_ratio[gemma_mask], alpha=0.4, s=15, c='tab:orange', label='Gemma4')
    xr = [true_ratios.min(), true_ratios.max()]
    ax.plot(xr, [sl_mdre.slope * x + sl_mdre.intercept for x in xr], 'k--', lw=2, label=f'Fit (slope={sl_mdre.slope:.3f})')
    cx, cy = np.mean(true_ratios), np.mean(mdre_ratio)
    ax.plot(xr, [cy + (x - cx) for x in xr], ':', color='green', alpha=0.5, lw=1.5, label='Perfect (slope=1)')
    ax.set_xlabel("True log density ratio")
    ax.set_ylabel("h_0(x) - h_5(x)  [MDRE]")
    ax.set_title(f"Exp 8: MDRE (6-way)\nr={pr_mdre:.3f}, slope={sl_mdre.slope:.3f}, asym={asym_mdre:.2f}x")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    if exp7_ratio is not None:
        ax = axes[1]
        ax.scatter(true_ratios[qwen_mask], exp7_ratio[qwen_mask], alpha=0.4, s=15, c='tab:blue', label='Qwen3')
        ax.scatter(true_ratios[gemma_mask], exp7_ratio[gemma_mask], alpha=0.4, s=15, c='tab:orange', label='Gemma4')
        ax.plot(xr, [exp7_sl_obj.slope * x + exp7_sl_obj.intercept for x in xr], 'k--', lw=2, label=f'Fit (slope={exp7_sl_obj.slope:.3f})')
        ax.plot(xr, [cy + (x - cx) for x in xr], ':', color='green', alpha=0.5, lw=1.5, label='Perfect (slope=1)')
        ax.set_xlabel("True log density ratio")
        ax.set_ylabel("h(x) - log p_gemma  [NCE]")
        ax.set_title(f"Exp 7: NCE\nr={exp7_r:.3f}, slope={exp7_sl_obj.slope:.3f}, asym={asym_exp7:.2f}x")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(RESULTS_DIR / "plot_mdre_vs_nce.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---- Save ----
    print("\n[5/5] Saving results...")
    results = {
        "mdre": {
            "combined": {
                "pearson_r": round(float(pr_mdre), 4),
                "spearman_r": round(float(sr_mdre), 4),
                "slope": round(float(sl_mdre.slope), 4),
                "h_diff_std": round(float(np.std(mdre_ratio)), 2),
            },
            "asymmetry": {
                "qwen_residual_std": round(float(np.std(qwen_resid_mdre)), 2),
                "gemma_residual_std": round(float(np.std(gemma_resid_mdre)), 2),
                "asymmetry_ratio": round(float(asym_mdre), 2),
            },
            "per_domain": domain_metrics_mdre,
        },
    }
    if exp7_ratio is not None:
        results["exp7_nce"] = {
            "pearson_r": round(float(exp7_r), 4),
            "slope": round(float(exp7_sl_obj.slope), 4),
            "asymmetry_ratio": round(float(asym_exp7), 2),
        }

    with open(RESULTS_DIR / "metrics.json", "w") as f:
        json.dump(results, f, indent=2)

    lines = [
        "=" * 60,
        "EXPERIMENT 8: MDRE WITH TEMPERATURE BRIDGES",
        "=" * 60, "",
        f"MDRE (h_0 - h_5 vs true ratio):",
        f"  Pearson r:  {pr_mdre:.4f}",
        f"  Slope:      {sl_mdre.slope:.4f}",
        f"  h_diff std: {np.std(mdre_ratio):.1f}", "",
        f"Asymmetry (MDRE):",
        f"  Qwen resid_std:  {np.std(qwen_resid_mdre):.1f}",
        f"  Gemma resid_std: {np.std(gemma_resid_mdre):.1f}",
        f"  Ratio: {asym_mdre:.2f}x", "",
    ]
    if exp7_ratio is not None:
        lines.extend([
            f"Exp 7 NCE comparison:",
            f"  r={exp7_r:.4f}, slope={exp7_sl_obj.slope:.4f}, asymmetry={asym_exp7:.2f}x", "",
            f"MDRE more symmetric? {'YES' if asym_mdre < asym_exp7 else 'NO'} "
            f"(MDRE={asym_mdre:.2f}x vs NCE={asym_exp7:.2f}x)",
        ])
    lines.extend(["", "Per-domain (MDRE):"])
    for dom, m in domain_metrics_mdre.items():
        lines.append(f"  {dom}: r={m['r']:.4f} slope={m['slope']:.4f} pair_acc={m['pair_acc']:.4f}")

    summary = "\n".join(lines)
    with open(RESULTS_DIR / "summary.txt", "w") as f:
        f.write(summary)
    print("\n" + summary)


if __name__ == "__main__":
    main()
