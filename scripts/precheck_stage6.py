#!/usr/bin/env python3
"""Stage 6 pre-check. Save to scripts/ and run from the repo root.

Stage 6 matches KG reactions against the mechanism index. Both sides must go
through the SAME canonicaliser or nothing matches. This confirms the join
works before a full rebuild, and that the hold-out has not leaked.

    python scripts/precheck_stage6.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data_extraction import DataExtractor
from pipeline.main import canonical_reaction_key


def main():
    ex = DataExtractor()
    uspto = ex.extract_from_uspto_50k()
    mech = ex.extract_from_mech_uspto_31k()

    # the index stage 6 will build
    index = {}
    unusable = 0
    for _, row in mech.iterrows():
        key = canonical_reaction_key(row.get("reaction_smiles"))
        steps = row.get("mechanistic_steps")
        if key and isinstance(steps, str) and steps.strip():
            index[key] = steps.strip()
        else:
            unusable += 1

    print(f"mech rows returned        {len(mech):,}   "
          f"(expect the POST-holdout count, not 31,364)")
    print(f"  unique keys in index    {len(index):,}   "
          f"(difference = duplicate SMILES, harmless)")
    print(f"  no key or no steps      {unusable:,}")

    if not index:
        print("\nFAIL  index is empty -- check the mechanistic_steps column name")
        return 1

    # what stage 6 will actually attach
    kg_rows = list(uspto["reaction_smiles"]) + list(mech["reaction_smiles"])
    hits = sum(1 for s in kg_rows if canonical_reaction_key(s) in index)
    print(f"\nKG reactions              {len(kg_rows):,}")
    print(f"  would get a mechanism   {hits:,}  ({hits / len(kg_rows):.1%})")

    # the hold-out must be unreachable by BOTH routes
    holdout_path = Path("data/processed/mech_uspto_31k_holdout.jsonl")
    leaked = False
    if holdout_path.exists():
        held = [json.loads(l) for l in holdout_path.open(encoding="utf-8")]
        held_keys = {canonical_reaction_key(r.get("reaction_smiles")) for r in held}
        held_keys.discard(None)

        via_index = len(held_keys & set(index))
        uspto_keys = {k for k in (canonical_reaction_key(s)
                                  for s in uspto["reaction_smiles"]) if k}
        via_uspto = len(held_keys & uspto_keys)

        print(f"\nhold-out records          {len(held):,}")
        print(f"  leaked via mech index   {via_index}   MUST be 0")
        print(f"  leaked via USPTO-50k    {via_uspto}   MUST be 0")
        leaked = bool(via_index or via_uspto)

        overlap = len(set(index) & uspto_keys)
        print(f"\nmech reactions also in USPTO-50k   {overlap:,} "
              f"({overlap / len(index):.1%} of the index)")
        print(f"eligible hold-out pool             {len(index) - overlap:,}")
        if leaked:
            print("\nFAIL  held-out reactions are reachable from the KG")
            return 1
    else:
        print(f"\nWARN  no hold-out file at {holdout_path}")

    # step-delimiter sanity: the count feeding mechanism_step_nodes
    sample = list(index.values())[:200]
    for delim in ("|", ";", ",", ">>"):
        counts = [len([s for s in v.split(delim) if s.strip()]) for v in sample]
        avg = sum(counts) / len(counts)
        print(f"  delimiter {delim!r:5s} -> {avg:.2f} steps/mechanism on average")
    print("\nPick the delimiter giving a plausible 2-6 steps and set it in stage 6.")

    ok = hits > 0.9 * len(index)
    print(f"\n{'PASS' if ok else 'FAIL'}  "
          f"{'join works' if ok else 'join is losing reactions -- canonicaliser mismatch'}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())