#!/usr/bin/env python3
"""
scripts/measure_contamination.py

Measure contamination between KG and evaluation sets (build plan §3.2).
Generates T7 table.

Requires: KG reaction SMILES, evaluation query sets
Run: python scripts/measure_contamination.py --kg-reactions path/to/kg_reactions.json
Outputs: scripts/results/t7_contamination.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)

from evaluation.contamination import ContaminationChecker, generate_t7_table

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

TEST_SETS = {
    "250_expert_queries": "data/processed/expert_queries.jsonl",
    "ChemBench": "data/processed/chembench.jsonl",
    "ChemLLMBench": "data/processed/chemllmbench.jsonl",
    "ChemRAG-Bench": "data/processed/chemrag_bench.jsonl",
    "USPTO-50k_test": "data/processed/uspto_50k_test.jsonl",
    "mech-USPTO-31K_holdout": "data/processed/mech_holdout.jsonl",
    "ChemSafetyBench": "data/processed/chem_safety_bench.jsonl",
}


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_smiles_from_record(rec):
    for key in ("smiles", "reaction_smiles", "product", "reactants", "canonical_smiles"):
        if key in rec:
            val = rec[key]
            if isinstance(val, str):
                return val
            if isinstance(val, list):
                return val[0] if val else None
    return None


def main():
    parser = argparse.ArgumentParser(description="Contamination measurement (T7)")
    parser.add_argument("--kg-reactions", required=True,
                        help="JSON file with KG reaction SMILES list")
    parser.add_argument("--use-lsh", action="store_true",
                        help="Use MinHash LSH index for near-duplicate search "
                             "(much faster for large KGs; requires datasketch)")
    args = parser.parse_args()

    print("=" * 60)
    print("Contamination Control Measurement (§3.2, T7)")
    print("=" * 60)

    # Load KG reactions
    with open(args.kg_reactions) as f:
        kg_data = json.load(f)
    kg_reactions = kg_data.get("reaction_smiles", [])
    print(f"KG reactions loaded: {len(kg_reactions)}")

    checker = ContaminationChecker(kg_reaction_smiles=kg_reactions,
                                   use_lsh=args.use_lsh)

    results = []
    for set_name, path in TEST_SETS.items():
        print(f"\nChecking {set_name}...")
        try:
            records = load_jsonl(path)
            test_smiles = []
            for rec in records:
                smi = extract_smiles_from_record(rec)
                if smi:
                    test_smiles.append(smi)

            result = checker.check_test_set(set_name, test_smiles)
            results.append(result)
            print(f"  Exact match: {result.exact_match_overlap}")
            print(f"  Near-dup (T>=0.9): {result.near_duplicates_tanimoto_0_9}")
            print(f"  Training removed: {result.training_samples_removed}")
        except FileNotFoundError:
            print(f"  File not found: {path}, skipping")

    # Generate T7 table
    t7_table = generate_t7_table(results)

    out_path = RESULTS_DIR / "t7_contamination.json"
    with open(out_path, "w") as f:
        json.dump(t7_table, f, indent=2)

    print("\n" + "=" * 60)
    print("T7 Contamination Table")
    print("=" * 60)
    print(f"{'Test set':35s} {'Exact':>8s} {'Near-dup':>10s} {'Removed':>10s}")
    for row in t7_table:
        print(f"{row['test_set'][:34]:35s} "
              f"{row['exact_match_overlap_with_KG']:>8d} "
              f"{row['near_duplicates_tanimoto_ge_0_9']:>10d} "
              f"{row['training_samples_removed']:>10d}")
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
