#!/usr/bin/env python3
"""Compute the mech-USPTO-31K hold-out ONCE. Save to scripts/ and run from
the repo root, before any rebuild:

    python scripts/make_holdout.py

Writes data/processed/mech_uspto_31k_holdout.jsonl. After this, nothing else
computes the split -- the extractor only reads this file. Re-run it only if
you deliberately want a different hold-out, and never between a rebuild and
an evaluation.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pipeline.data_extraction import (
    DataExtractor, canonical_reaction_key, in_holdout,
)

HOLDOUT_FRAC = 0.14      # of the ELIGIBLE pool, not of all 31,364
SRC = Path("data/processed/mech_uspto_31k.jsonl")
OUT = Path("data/processed/mech_uspto_31k_holdout.jsonl")


def main():
    if OUT.exists():
        n = sum(1 for _ in OUT.open(encoding="utf-8"))
        print(f"{OUT} already exists with {n:,} records.")
        print("Delete it first if you really want a different hold-out.")
        return 1

    # Reactions already in the KG through USPTO-50k cannot be held out:
    # they are in the graph whatever we do with the mech file.
    ex = DataExtractor()
    uspto = ex.extract_from_uspto_50k()
    uspto_keys = {k for k in (canonical_reaction_key(s)
                              for s in uspto["reaction_smiles"]) if k}
    print(f"USPTO-50k in KG           {len(uspto):,} rows, {len(uspto_keys):,} keys")

    records = []
    with SRC.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            rxn = rec.get("updated_reaction") or rec.get("original_reactions") or ""
            if ">>" not in rxn:
                continue
            rec["_rxn"] = rxn
            rec["_key"] = canonical_reaction_key(rxn)
            records.append(rec)

    eligible = [r for r in records if r["_key"] and r["_key"] not in uspto_keys]
    held = [r for r in eligible if in_holdout(r["_rxn"], HOLDOUT_FRAC)]

    print(f"mech records              {len(records):,}")
    print(f"  also in USPTO-50k       {len(records) - len(eligible):,}  (cannot be held out)")
    print(f"  eligible pool           {len(eligible):,}")
    print(f"  held out @ {HOLDOUT_FRAC:.0%}          {len(held):,}")
    print(f"  loaded into KG          {len(records) - len(held):,}")

    held_keys = {r["_key"] for r in held}
    assert not (held_keys & uspto_keys), "hold-out overlaps USPTO-50k"

    with OUT.open("w", encoding="utf-8") as fh:
        for rec in held:
            rec.pop("_rxn", None)
            rec.pop("_key", None)
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"\nwrote {len(held):,} records -> {OUT}")
    print("The extractor will now read this file and exclude these reactions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())