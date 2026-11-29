#!/usr/bin/env python3
"""
scripts/extract_kg_reactions_fast.py

Extract reaction SMILES from fast JSONL sources for contamination checking (T7).
Skips ORD (slow protobuf parsing) - use --include-ord if needed.

Run: python scripts/extract_kg_reactions_fast.py [--include-ord]
Output: output/kg_reactions.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data_extraction import DataExtractor

OUTPUT_PATH = Path("output/kg_reactions.json")

def main(include_ord=False):
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    extractor = DataExtractor()

    all_reactions = []

    # USPTO-50k (fast JSONL)
    uspto50k = extractor.extract_from_uspto_50k()
    print(f"USPTO-50k: {len(uspto50k)} reactions")
    all_reactions.extend(uspto50k.to_dict("records"))

    # mech-USPTO-31K (fast JSONL)
    mech = extractor.extract_from_mech_uspto_31k()
    print(f"mech-USPTO-31K: {len(mech)} reactions")
    all_reactions.extend(mech.to_dict("records"))

    # ChemSafetyBench (fast JSONL)
    safety = extractor.extract_from_chem_safety_bench()
    print(f"ChemSafetyBench: {len(safety)} reactions")
    all_reactions.extend(safety.to_dict("records"))

    # ChemBench (fast parquet)
    bench = extractor.extract_from_chembench()
    print(f"ChemBench: {len(bench)} reactions")
    all_reactions.extend(bench.to_dict("records"))

    # ORD (slow protobuf - optional)
    if include_ord:
        ord_reactions = extractor.extract_from_ord(limit=5000)
        print(f"ORD: {len(ord_reactions)} reactions")
        all_reactions.extend(ord_reactions.to_dict("records"))

    # Deduplicate by reaction_smiles
    seen = set()
    unique_reactions = []
    for rec in all_reactions:
        smi = rec.get("reaction_smiles", "")
        if smi and smi not in seen:
            seen.add(smi)
            unique_reactions.append({"reaction_smiles": smi})

    print(f"\nTotal reactions extracted: {len(all_reactions)}")
    print(f"Unique reactions: {len(unique_reactions)}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump({"reaction_smiles": [r["reaction_smiles"] for r in unique_reactions]}, f)

    print(f"Wrote {len(unique_reactions)} unique reaction SMILES to {OUTPUT_PATH}")

if __name__ == "__main__":
    include_ord = "--include-ord" in sys.argv
    main(include_ord)
