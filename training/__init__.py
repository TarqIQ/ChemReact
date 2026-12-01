# training/__init__.py

"""QLoRA fine-tuning of Llama-3.1-8B-Instruct for chemical dialogue (§1.3).

Build plan §1.3:
- QLoRA (Dettmers et al., arXiv:2305.14314)
- 4-bit NF4, double quantisation, bf16 compute
- All 7 linear layers as target modules
- r=64, alpha=16, dropout=0.05
- LR 2e-4, cosine schedule, warmup 0.03
- Effective batch 128 via gradient accumulation
- 3 seeds, report mean ± SD
"""

from training.finetune_chemllm import (
    finetune_chemllm,
    run_3_seeds,
    QLORA_CONFIG,
    TRAINING_CONFIG,
    SEEDS,
)

__all__ = [
    "finetune_chemllm",
    "run_3_seeds",
    "QLORA_CONFIG",
    "TRAINING_CONFIG",
    "SEEDS",
]
