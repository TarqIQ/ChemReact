#!/usr/bin/env python3
"""
scripts/measure_memory_training.py

Measure peak GPU memory and training time per seed for QLoRA fine-tuning
per build plan §1.3.

Requires: GPU (RTX-4080 16 GB), HF access to meta-llama/Llama-3.1-8B-Instruct,
training dataset at data/processed/train.jsonl
Run: python scripts/measure_memory_training.py
Outputs: scripts/results/training_seed{seed}.json, scripts/results/training_summary.json
"""

import json
import sys
import torch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from training.finetune_chemllm import finetune_chemllm, SEEDS

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

DATASET_PATH = "data/processed/train.jsonl"  # Update to your actual path


def measure_seed(seed: int, dataset_path: str):
    """Run QLoRA fine-tuning for one seed and capture memory + time."""
    print(f"\n{'='*60}")
    print(f"Seed {seed}")
    print(f"{'='*60}")

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.empty_cache()

    stats = finetune_chemllm(
        base_model="meta-llama/Llama-3.1-8B-Instruct",
        dataset_path=dataset_path,
        output_dir=str(RESULTS_DIR / f"chemllm_finetuned_seed{seed}"),
        seed=seed,
    )

    peak_gb = torch.cuda.max_memory_allocated() / (1024**3)
    reserved_gb = torch.cuda.max_memory_reserved() / (1024**3)

    stats["peak_gpu_memory_allocated_gb"] = round(peak_gb, 2)
    stats["peak_gpu_memory_reserved_gb"] = round(reserved_gb, 2)
    stats["gpu"] = "NVIDIA RTX-4080 (16 GB VRAM)"

    # Save per-seed results
    seed_path = RESULTS_DIR / f"training_seed{seed}.json"
    with open(seed_path, "w") as f:
        json.dump(stats, f, indent=2)

    print(f"Peak GPU memory allocated: {peak_gb:.2f} GB")
    print(f"Peak GPU memory reserved:  {reserved_gb:.2f} GB")
    print(f"Trainable parameters: {stats['trainable_parameters']:,}")
    print(f"Adapter size: {stats['adapter_size_mb']:.2f} MB")

    return stats


def main():
    print("=" * 60)
    print("QLoRA Memory & Training Measurement (§1.3)")
    print("=" * 60)

    if not torch.cuda.is_available():
        print("ERROR: No GPU available. Cannot measure training memory/time.")
        return

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Total GPU memory: {torch.cuda.get_device_properties(0).total_memory / (1024**3):.1f} GB")
    print(f"Seeds: {SEEDS}")
    print(f"Dataset: {DATASET_PATH}")

    results = []
    for seed in SEEDS:
        try:
            seed_stats = measure_seed(seed, DATASET_PATH)
            results.append(seed_stats)
        except Exception as e:
            print(f"ERROR seed {seed}: {e}")
            results.append({"seed": seed, "error": str(e)})

    # Compute summary (mean ± SD)
    valid = [r for r in results if "error" not in r]
    if valid:
        trainable = [r["trainable_parameters"] for r in valid]
        peak_mem = [r["peak_gpu_memory_allocated_gb"] for r in valid]
        runtime = [r.get("train_runtime", 0) for r in valid]

        def mean_sd(vals):
            m = sum(vals) / len(vals)
            sd = (sum((x - m) ** 2 for x in vals) / len(vals)) ** 0.5
            return round(m, 4), round(sd, 4)

        tm_mean, tm_sd = mean_sd(trainable)
        mm_mean, mm_sd = mean_sd(peak_mem)
        tr_mean, tr_sd = mean_sd(runtime)

        summary = {
            "n_seeds": len(valid),
            "seeds": SEEDS,
            "trainable_parameters": {"mean": tm_mean, "sd": tm_sd},
            "peak_gpu_memory_gb": {"mean": mm_mean, "sd": mm_sd},
            "train_runtime_seconds": {"mean": tr_mean, "sd": tr_sd},
            "train_runtime_gpu_hours": {
                "mean": round(tr_mean / 3600, 4),
                "sd": round(tr_sd / 3600, 4),
            },
            "adapter_size_mb_mean": round(
                sum(r["adapter_size_mb"] for r in valid) / len(valid), 2
            ),
            "per_seed_results": results,
        }

        summary_path = RESULTS_DIR / "training_summary.json"
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)

        print("\n" + "=" * 60)
        print("Training Summary (mean ± SD over seeds)")
        print("=" * 60)
        print(f"Trainable parameters: {tm_mean:,} ± {tm_sd:,}")
        print(f"Peak GPU memory: {mm_mean:.2f} ± {mm_sd:.2f} GB")
        print(f"Training time: {tr_mean:.1f} ± {tr_sd:.1f} s "
              f"({tr_mean/3600:.2f} ± {tr_sd/3600:.2f} GPU-hours)")
        print(f"Summary saved to {summary_path}")
    else:
        print("No valid seed results to summarize.")


if __name__ == "__main__":
    main()
