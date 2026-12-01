#!/usr/bin/env python3
"""
scripts/create_test_sets.py

Create the missing evaluation test-set JSONL files expected by
scripts/measure_contamination.py (build plan §3.2, T7 contamination).

Creates:
  data/processed/uspto_50k_test.jsonl      - split from raw_test.jsonl (USPTO-50k)
  data/processed/mech_holdout.jsonl        - hold-out from mech_uspto_31k.jsonl
  data/processed/chembench.jsonl           - placeholder (needs external ChemBench data)
  data/processed/chemllmbench.jsonl        - placeholder (needs external ChemLLMBench data)
  data/processed/chemrag_bench.jsonl       - placeholder (needs external ChemRAG-Bench data)
  data/processed/chem_safety_bench.jsonl   - placeholder (needs external ChemSafetyBench data)

Each record format (matching expert_queries.jsonl):
  {"query_id": "...", "query_text": "...", "task_category": "...",
   "gold_answer": "...", "gold_reaction": "...", "reaction_smiles": "..."}

Run: python scripts/create_test_sets.py
"""
import json
import os
import random
from pathlib import Path

PROCESSED = Path("data/processed")
RESULTS = Path("scripts/results")
PROCESSED.mkdir(parents=True, exist_ok=True)
RESULTS.mkdir(parents=True, exist_ok=True)

random.seed(42)


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records):,} records to {path}")


def load_jsonl(path):
    records = []
    if not os.path.exists(path):
        return records
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_reaction_smiles(rec):
    """Try to find a reaction SMILES in a record."""
    for key in ("reaction_smiles", "smiles", "canonical_smiles", "gold_reaction",
                "updated_reaction", "original_reactions", "reaction"):
        if key in rec and isinstance(rec[key], str):
            return rec[key]
    if "reactants>reagents>production" in rec:
        # USPTO format with atom maps -> strip maps to get clean reaction
        raw = rec["reactants>reagents>production"]
        if ">>" in raw:
            return raw
    return None


def strip_atom_maps(smiles):
    """Remove RDKit atom-map numbers from a reaction SMILES."""
    import re
    if not smiles or ">>" not in smiles:
        return smiles
    reactants, products = smiles.split(">>", 1)
    def clean_side(side):
        mols = []
        for tok in side.split("."):
            tok = re.sub(r":\d+", "", tok.strip())
            if tok:
                mols.append(tok)
        return ".".join(mols)
    return f"{clean_side(reactants)}>>{clean_side(products)}"


def main():
    created = []

    # ═══════════════════════════════════════════════════════════════════════════
    # USPTO-50k test split from raw_test.jsonl
    # ═══════════════════════════════════════════════════════════════════════════
    raw_test = load_jsonl(PROCESSED / "raw_test.jsonl")
    uspto_test = []
    for i, rec in enumerate(raw_test):
        smi = extract_reaction_smiles(rec)
        if smi:
            uspto_test.append({
                "query_id": f"uspto50k_test_{i:05d}",
                "query_text": f"USPTO-50k test reaction {i}",
                "task_category": "forward_prediction",
                "gold_answer": smi.split(">>")[-1] if ">>" in smi else smi,
                "gold_reaction": smi,
                "reaction_smiles": strip_atom_maps(smi),
            })
    write_jsonl(PROCESSED / "uspto_50k_test.jsonl", uspto_test)
    created.append("uspto_50k_test.jsonl")

    # ═══════════════════════════════════════════════════════════════════════════
    # mech-USPTO-31K hold-out (20% held out for testing)
    # ═══════════════════════════════════════════════════════════════════════════
    mech = load_jsonl(PROCESSED / "mech_uspto_31k.jsonl")
    mech_holdout = []
    n_holdout = max(1, int(len(mech) * 0.2))
    holdout_indices = set(random.sample(range(len(mech)), n_holdout))
    for i, rec in enumerate(mech):
        if i in holdout_indices:
            smi = extract_reaction_smiles(rec)
            if smi:
                mech_holdout.append({
                    "query_id": f"mech31k_holdout_{i:05d}",
                    "query_text": f"mech-USPTO-31K hold-out reaction {i}",
                    "task_category": "mechanism_prediction",
                    "gold_answer": smi.split(">>")[-1] if ">>" in smi else smi,
                    "gold_reaction": smi,
                    "reaction_smiles": strip_atom_maps(smi),
                })
    write_jsonl(PROCESSED / "mech_holdout.jsonl", mech_holdout)
    created.append("mech_holdout.jsonl")

    # ═══════════════════════════════════════════════════════════════════════════
    # External benchmarks - placeholder files (need real external data)
    # These benchmarks must be downloaded separately from their sources.
    # The files below are properly formatted but empty; populate them with
    # real benchmark reaction SMILES before running contamination checks.
    # ═══════════════════════════════════════════════════════════════════════════
    placeholders = {
        "chembench.jsonl": "ChemBench (external benchmark - download from jablonkagroup/ChemBench)",
        "chemllmbench.jsonl": "ChemLLMBench (external benchmark)",
        "chemrag_bench.jsonl": "ChemRAG-Bench (external benchmark)",
        "chem_safety_bench.jsonl": "ChemSafetyBench (external benchmark)",
    }
    for fname, note in placeholders.items():
        path = PROCESSED / fname
        if not path.exists():
            with open(path, "w", encoding="utf-8") as f:
                f.write(json.dumps({
                    "query_id": "placeholder_001",
                    "query_text": f"PLACEHOLDER - {note}. Replace with real benchmark reaction data.",
                    "task_category": "forward_prediction",
                    "gold_answer": "",
                    "gold_reaction": "",
                    "reaction_smiles": "",
                }, ensure_ascii=False) + "\n")
            print(f"Created placeholder: {path} ({note})")
            created.append(fname)
        else:
            print(f"Already exists: {path}")

    print("\n" + "=" * 60)
    print("Test set creation complete")
    print("=" * 60)
    for f in created:
        print(f"  data/processed/{f}")
    print("\nNext step: run contamination measurement:")
    print("  python scripts/measure_contamination.py --kg-reactions scripts/results/kg_reaction_smiles.json --use-lsh")


if __name__ == "__main__":
    main()
