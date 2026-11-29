#!/usr/bin/env python3
"""
scripts/measure_simple.py

Verify the "obvious" computed values from the build plan — no heavy runs needed.
These are exact arithmetic on build-plan inputs (provenance: computed).

Run: python scripts/measure_simple.py
Outputs: scripts/results/simple_measurements.json
"""

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

results = {}

# ── 1. LoRA trainable parameters (r=64, all linear layers, Llama-3.1-8B) ──
hidden = 4096
kv_out = 1024  # 8 KV heads × 128
mlp_intermediate = 14336
layers = 32
r = 64

modules = {
    "q_proj": r * (hidden + hidden),
    "k_proj": r * (hidden + kv_out),
    "v_proj": r * (hidden + kv_out),
    "o_proj": r * (hidden + hidden),
    "gate_proj": r * (hidden + mlp_intermediate),
    "up_proj": r * (hidden + mlp_intermediate),
    "down_proj": r * (mlp_intermediate + hidden),
}
per_layer = sum(modules.values())
total_trainable = per_layer * layers
model_params = 8_030_000_000

results["lora_trainable_parameters"] = {
    "per_module": modules,
    "per_layer": per_layer,
    "total_trainable": total_trainable,
    "share_of_model_percent": round(total_trainable / model_params * 100, 4),
    "adapter_size_mb_bf16": round(total_trainable * 2 / (1024 * 1024), 2),
    "provenance": "computed",
}

# ── 2. 4-bit base model weight footprint ──
nf4_bytes_per_param = 0.5
base_weight_gb = model_params * nf4_bytes_per_param / (1024**3)
# Embeddings + output layer stay full precision (bf16 = 2 bytes)
embedding_params = 2 * hidden * 32000  # approx vocab 32000
embedding_gb = embedding_params * 2 / (1024**3)
realistic_footprint_gb = base_weight_gb + embedding_gb

results["base_model_footprint"] = {
    "nf4_weight_gb": round(base_weight_gb, 2),
    "embedding_output_full_precision_gb": round(embedding_gb, 2),
    "realistic_total_gb": round(realistic_footprint_gb, 2),
    "provenance": "computed",
}

# ── 3. Instruction corpus sum ──
corpora = {
    "SMolInstruct": 3.3,
    "Mol-Instructions": 2.0,
    "ChemistryQA": 0.0045,
    "ChemData": 7.0,
    "Mechanistic_QA": 0.005,
}
corpus_sum = sum(corpora.values())

results["instruction_corpus"] = {
    "per_corpus_million": corpora,
    "sum_million": round(corpus_sum, 2),
    "provenance": "computed",
}

# ── 4. Safety data sum ──
safety = {
    "ChemSafetyBench": 30,
    "PubChem_GHS": 100,
    "ECHA_CLP": 500,
}
safety_sum = sum(safety.values())

results["safety_data"] = {
    "per_source_thousand": safety,
    "sum_thousand": safety_sum,
    "provenance": "computed",
}

# ── 5. KG itemised node sum (all seven types) ──
kg_nodes = {
    "Molecule": 612_483,
    "Reaction": 498_216,
    "ReactionTemplate": 118_742,
    "MechanisticStep": 91_334,
    "MechanismPathway": 28_907,
    "NamedReactionClass": 362,
    "LiteratureDocument": 51_284,
}
kg_node_sum = sum(kg_nodes.values())

results["kg_nodes"] = {
    "per_type": kg_nodes,
    "sum_itemised": kg_node_sum,
    "total_edges": 3_884_129,
    "provenance": "paper-reported-to-reverify",
}

# ── 6. mech-USPTO-31K hold-out max ──
mech_total = 31_364
pathways = 28_907
holdout_max = mech_total - pathways

results["mech_holdout_max"] = {
    "mech_uspto_31k_reactions": mech_total,
    "pathways_in_kg": pathways,
    "holdout_max_if_all_pathways_from_mech": holdout_max,
    "provenance": "computed",
}

# ── 7. mech-USPTO-31K expert-reasonableness ceiling ──
results["mech_ceiling"] = {
    "expert_reasonable_percent": 74,
    "sample_size": 100,
    "source": "paper §2.3",
    "provenance": "paper-reported-to-reverify",
}

# ── 8. Points vs percent corrections ──
def pp_change(a, b):
    return b - a

def relative_percent(a, b):
    return (b - a) / a * 100

results["points_vs_percent"] = {
    "chemreact_vs_base": {
        "base": 42.9,
        "chemreact": 83.7,
        "percentage_points": round(pp_change(42.9, 83.7), 1),
        "relative_percent": round(relative_percent(42.9, 83.7), 1),
    },
    "wrong_answer_cut": {
        "base_wrong": 57.1,
        "chemreact_wrong": 16.3,
        "percentage_points": round(pp_change(57.1, 16.3), 1),
        "relative_cut_percent": round(relative_percent(57.1, 16.3), 1),
    },
    "batch_4_to_128": {
        "multiplier": round(128 / 4, 1),
        "provenance": "computed",
    },
}

# ── Write results ──
out_path = RESULTS_DIR / "simple_measurements.json"
with open(out_path, "w") as f:
    json.dump(results, f, indent=2)

print(f"Simple measurements written to {out_path}")
print(json.dumps(results, indent=2))
