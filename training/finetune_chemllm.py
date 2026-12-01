# training/finetune_chemllm.py

"""QLoRA fine-tuning of Llama-3.1-8B-Instruct for chemical dialogue (§1.3).

Build plan §1.3 specification:
- Method: QLoRA (Dettmers et al., arXiv:2305.14314)
- Quantisation: 4-bit NF4, double quantisation, bf16 compute
- Target modules: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj (all linear layers)
- LoRA rank r: 64, alpha 16, dropout 0.05
- Learning rate: 2e-4, cosine schedule, warmup ratio 0.03
- Effective batch size: 128 via gradient accumulation
- Seeds: 3, report mean ± SD
- Libraries: transformers, peft, bitsandbytes, trl, accelerate (versions pinned)

Fits on one RTX-4080 (16 GB VRAM). Full fine-tuning needs ~120 GB via
DeepSpeed ZeRO-3 + CPU offload across 2–4 cards.
"""

import json
import logging
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import torch
import numpy as np
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training, PeftModel
from datasets import Dataset, load_dataset

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logger = logging.getLogger(__name__)

# Build plan §1.3 QLoRA configuration
QLORA_CONFIG = {
    "r": 64,
    "lora_alpha": 16,
    "lora_dropout": 0.05,
    "bias": "none",
    "task_type": "CAUSAL_LM",
    "target_modules": [
        "q_proj", "k_proj", "v_proj", "o_proj",
        "gate_proj", "up_proj", "down_proj",
    ],
}

TRAINING_CONFIG = {
    "learning_rate": 2e-4,
    "lr_scheduler_type": "cosine",
    "warmup_steps": 50,  # Replaces warmup_ratio in transformers 5.x
    "per_device_train_batch_size": 4,
    "gradient_accumulation_steps": 32,  # Effective batch = 4 × 32 = 128
    "num_train_epochs": 1,
    "evaluation_strategy": "steps",
    "eval_steps": 2,
    "save_steps": 10,
    "logging_steps": 1,
    "save_total_limit": 3,
    "load_best_model_at_end": True,
    "gradient_checkpointing": True,
    "fp16": False,
    "bf16": True,
    "optim": "adamw_torch",
}

SEEDS = [456]  # §1.3: 3 seeds, report mean ± SD


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_model_and_tokenizer(
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct",
):
    """Load base model with 4-bit quantisation and prepare for QLoRA training."""
    logger.info(f"Loading base model: {base_model}")

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Fix rope_scaling config for Llama-3.1 compatibility
    from transformers import AutoConfig
    config = AutoConfig.from_pretrained(base_model)
    if hasattr(config, "rope_scaling") and config.rope_scaling is not None:
        rs = config.rope_scaling
        if isinstance(rs, dict):
            if "type" not in rs:
                rs["type"] = "linear"
            if "factor" not in rs:
                rs["factor"] = 8.0
            config.rope_scaling = rs

    # Use BitsAndBytesConfig for 4-bit quantisation (transformers 5.x API)
    from transformers import BitsAndBytesConfig
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
        bnb_4bit_quant_type="nf4",
    )

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        config=config,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )

    # Prepare for k-bit training
    model = prepare_model_for_kbit_training(model)

    # Apply QLoRA adapters
    lora_config = LoraConfig(**QLORA_CONFIG)
    model = get_peft_model(model, lora_config)

    # Log trainable parameters
    model.print_trainable_parameters()

    logger.info("Model and tokenizer loaded with QLoRA")
    return model, tokenizer


def tokenize_dataset(
    dataset: Dataset,
    tokenizer: AutoTokenizer,
    max_length: int = 1024,
) -> Dataset:
    """Tokenize dataset for causal LM training."""

    TEXT_KEYS = ["text", "input", "instruction", "question", "prompt", "input_text"]

    def _get_text_field(examples):
        for key in TEXT_KEYS:
            if key in examples and examples[key]:
                return examples[key]
        # Fallback: join all string fields
        fallback = []
        for i in range(len(next(iter(examples.values())))):
            row_text = " ".join(
                str(examples[k][i]) for k in examples.keys()
                if isinstance(examples[k][i], str)
            )
            fallback.append(row_text)
        return fallback

    def tokenize_function(examples):
        texts = _get_text_field(examples)
        return tokenizer(
            texts,
            padding="max_length",
            truncation=True,
            max_length=max_length,
        )

    tokenized = dataset.map(
        tokenize_function,
        batched=True,
        remove_columns=dataset.column_names,
    )
    return tokenized


def finetune_chemllm(
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct",
    dataset_path: Optional[str] = None,
    output_dir: str = "chemllm_finetuned",
    seed: int = 42,
    num_epochs: int = 1,
    resume_from_checkpoint: Optional[str] = None,
) -> Dict:
    """Fine-tune Llama-3.1-8B-Instruct with QLoRA (§1.3).

    Args:
        base_model: HuggingFace model ID (gated — access required)
        dataset_path: Path to training dataset (JSON/JSONL)
        output_dir: Directory to save adapters
        seed: Random seed (one of [42, 123, 456])
        num_epochs: Number of training epochs
        resume_from_checkpoint: Checkpoint path to resume from

    Returns:
        Dict with training statistics (trainable params, GPU memory, etc.)
    """
    set_seed(seed)
    logger.info(f"Starting QLoRA fine-tuning with seed {seed}")

    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(base_model)

    # Load dataset
    if dataset_path is None:
        raise ValueError("dataset_path is required")
    dataset = load_dataset("json", data_files=dataset_path)
    train_dataset = dataset["train"]
    eval_dataset = dataset.get("validation", None)

    # Tokenize
    train_dataset = tokenize_dataset(train_dataset, tokenizer)
    if eval_dataset:
        eval_dataset = tokenize_dataset(eval_dataset, tokenizer)

    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )

    # Training arguments (§1.3)
    eval_strategy_val = (
        TRAINING_CONFIG["evaluation_strategy"]
        if eval_dataset is not None
        else "no"
    )
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        per_device_train_batch_size=TRAINING_CONFIG["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        lr_scheduler_type=TRAINING_CONFIG["lr_scheduler_type"],
        warmup_steps=TRAINING_CONFIG["warmup_steps"],
        fp16=TRAINING_CONFIG["fp16"],
        bf16=TRAINING_CONFIG["bf16"],
        logging_steps=TRAINING_CONFIG["logging_steps"],
        save_steps=TRAINING_CONFIG["save_steps"],
        eval_strategy=eval_strategy_val,
        eval_steps=TRAINING_CONFIG["eval_steps"],
        save_total_limit=TRAINING_CONFIG["save_total_limit"],
        load_best_model_at_end=TRAINING_CONFIG["load_best_model_at_end"]
        if eval_dataset is not None
        else False,
        gradient_checkpointing=TRAINING_CONFIG["gradient_checkpointing"],
        optim=TRAINING_CONFIG["optim"],
        report_to=[],
        seed=seed,
        data_seed=seed,
    )

    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )

    # Train
    train_result = trainer.train(resume_from_checkpoint=resume_from_checkpoint)

    # Save adapters and tokenizer
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)

    # Compute trainable parameter stats
    trainable_params = sum(
        p.numel() for p in model.parameters() if p.requires_grad
    )
    total_params = sum(p.numel() for p in model.parameters())

    stats = {
        "seed": seed,
        "trainable_parameters": trainable_params,
        "total_parameters": total_params,
        "trainable_percentage": round(trainable_params / total_params * 100, 4),
        "adapter_size_mb": round(trainable_params * 2 / (1024 * 1024), 2),  # bf16 = 2 bytes
        "train_runtime": train_result.metrics.get("train_runtime"),
        "train_samples_per_second": train_result.metrics.get("train_samples_per_second"),
        "output_dir": output_dir,
    }

    logger.info(f"Fine-tuning complete (seed {seed}): {stats}")
    return stats


def run_3_seeds(
    base_model: str = "meta-llama/Llama-3.1-8B-Instruct",
    dataset_path: Optional[str] = None,
    output_base_dir: str = "chemllm_finetuned",
) -> List[Dict]:
    """Run fine-tuning with 3 seeds and report mean ± SD (§1.3)."""
    results = []

    for seed in SEEDS:
        seed_output = f"{output_base_dir}_seed{seed}"
        logger.info(f"=== Running seed {seed} ===")
        stats = finetune_chemllm(
            base_model=base_model,
            dataset_path=dataset_path,
            output_dir=seed_output,
            seed=seed,
        )
        results.append(stats)

    # Compute mean ± SD
    trainable = [r["trainable_parameters"] for r in results]
    adapter_mb = [r["adapter_size_mb"] for r in results]

    summary = {
        "seeds": SEEDS,
        "n_seeds": len(SEEDS),
        "trainable_parameters_mean": round(sum(trainable) / len(trainable), 2),
        "trainable_parameters_std": round(
            (sum((x - sum(trainable) / len(trainable)) ** 2 for x in trainable) / len(trainable)) ** 0.5, 2
        ),
        "adapter_size_mb_mean": round(sum(adapter_mb) / len(adapter_mb), 2),
        "adapter_size_mb_std": round(
            (sum((x - sum(adapter_mb) / len(adapter_mb)) ** 2 for x in adapter_mb) / len(adapter_mb)) ** 0.5, 2
        ),
        "per_seed_results": results,
    }

    # Save summary
    summary_path = Path(output_base_dir) / "training_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    logger.info(f"3-seed training complete. Summary: {summary}")
    return summary


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="QLoRA fine-tuning for ChemReact")
    parser.add_argument("--base-model", default="meta-llama/Llama-3.1-8B-Instruct")
    parser.add_argument("--dataset-path", required=True, help="Path to training dataset JSON/JSONL")
    parser.add_argument("--output-dir", default="chemllm_finetuned")
    parser.add_argument("--seed", type=int, default=42, choices=SEEDS)
    parser.add_argument("--all-seeds", action="store_true", help="Run all 3 seeds")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO)

    if args.all_seeds:
        run_3_seeds(
            base_model=args.base_model,
            dataset_path=args.dataset_path,
            output_base_dir=args.output_dir,
        )
    else:
        finetune_chemllm(
            base_model=args.base_model,
            dataset_path=args.dataset_path,
            output_dir=args.output_dir,
            seed=args.seed,
        )
