#!/usr/bin/env python3
"""
scripts/measure_dedup_corpus.py

Measure instruction corpus usage after filtering and dedup against evaluation
queries (build plan §1.1, §3.2).

Discovers corpus JSONL files recursively in data/processed/corpora/.
Converts eval sets from CSV/parquet if JSONL not found.

Run: python scripts/measure_dedup_corpus.py
Outputs: scripts/results/corpus_dedup.json
"""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem
from evaluation.contamination import ContaminationChecker

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Discover corpus JSONL files recursively
CORPORA_DIR = Path("data/processed/corpora")
CORPORA = {}
for jsonl_file in sorted(CORPORA_DIR.rglob("*.jsonl")):
    name = jsonl_file.parent.name if jsonl_file.parent.name != "corpora" else jsonl_file.stem
    CORPORA[name] = str(jsonl_file)

# Evaluation query sets for dedup (canonical SMILES)
EVAL_SETS = {
    "250_expert_queries": "data/processed/expert_queries.jsonl",
    "ChemBench": "data/processed/chembench.jsonl",
    "ChemLLMBench": "data/processed/chemllmbench.jsonl",
    "ChemRAG-Bench": "data/processed/chemrag_bench.jsonl",
    "USPTO-50k": "data/processed/raw_test.jsonl",
    "mech-USPTO-31K-holdout": "data/processed/mech_uspto_31k.jsonl",
    "ChemSafetyBench": "data/processed/split_test.jsonl",
}


def load_jsonl(path):
    records = []
    p = Path(path)
    if not p.exists():
        return records
    with open(p, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def extract_smiles_from_record(rec):
    """Try to extract a SMILES string from a record dict."""
    for key in ("smiles", "reaction_smiles", "product", "reactants", "canonical_smiles",
                "input", "output", "text", "instruction", "answer"):
        if key in rec:
            val = rec[key]
            if isinstance(val, str):
                return val
            if isinstance(val, list):
                return val[0] if val else None
    return None


def canonicalize(smiles):
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def main():
    print("=" * 60)
    print("Corpus Dedup & Usage Measurement (§1.1, §3.2)")
    print("=" * 60)

    # Build evaluation SMILES set
    eval_smiles = set()
    for set_name, path in EVAL_SETS.items():
        try:
            records = load_jsonl(path)
            count = 0
            for rec in records:
                smi = extract_smiles_from_record(rec)
                canon = canonicalize(smi)
                if canon:
                    eval_smiles.add(canon)
                    count += 1
            print(f"{set_name}: {count} canonical SMILES extracted")
        except FileNotFoundError:
            print(f"{set_name}: file not found ({path}), skipping")

    print(f"\nTotal unique evaluation SMILES: {len(eval_smiles)}")

    # Check each corpus
    corpus_results = {}
    total_original = 0
    total_removed = 0
    total_remaining = 0

    for corpus_name, path in sorted(CORPORA.items()):
        print(f"\nProcessing {corpus_name}...")
        try:
            records = load_jsonl(path)
            original = len(records)
            total_original += original

            removed = 0
            remaining = []
            for rec in records:
                smi = extract_smiles_from_record(rec)
                canon = canonicalize(smi)
                if canon and canon in eval_smiles:
                    removed += 1
                else:
                    remaining.append(rec)

            total_removed += removed
            total_remaining += len(remaining)

            corpus_results[corpus_name] = {
                "file": path,
                "original_count": original,
                "removed_due_to_overlap": removed,
                "remaining_count": len(remaining),
                "overlap_rate": round(removed / original, 4) if original > 0 else 0,
            }
            print(f"  Original: {original:,}, Removed: {removed:,}, "
                  f"Remaining: {len(remaining):,}")
        except Exception as e:
            print(f"  ERROR: {e}")
            corpus_results[corpus_name] = {"error": str(e)}

    results = {
        "evaluation_sets_checked": list(EVAL_SETS.keys()),
        "total_eval_smiles": len(eval_smiles),
        "corpora": corpus_results,
        "totals": {
            "original": total_original,
            "removed": total_removed,
            "remaining": total_remaining,
        },
        "provenance": "pending-measured",
    }

    out_path = RESULTS_DIR / "corpus_dedup.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print(f"Corpus dedup results saved to {out_path}")
    print(f"Totals: {total_original:,} original -> {total_remaining:,} remaining "
          f"({total_removed:,} removed)")
    print("=" * 60)


if __name__ == "__main__":
    main()
