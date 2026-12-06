#!/usr/bin/env python3
"""Small-batch pipeline check. Run from the repo root BEFORE a full rebuild.

    python scripts/smoke_test_pipeline.py

--ord-limit caps ORD only; the other extractors load entirely, so a plain
pipeline run is never small. This slices every source instead.
"""
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")

N_PER_SOURCE = 50

from pipeline.data_extraction import DataExtractor
from pipeline.atom_mapping import AtomMapper


def main():
    ex, mapper = DataExtractor(), AtomMapper(n_jobs=2)

    frames = {
        "USPTO-50k": ex.extract_from_uspto_50k(),
        "mech-USPTO-31K": ex.extract_from_mech_uspto_31k(),
        "ORD": ex.extract_from_ord(limit=N_PER_SOURCE),
    }

    print("\n--- source sizes as loaded ---")
    for name, df in frames.items():
        print(f"{name:16s} {len(df):,}")

    sample = frames["USPTO-50k"].head(N_PER_SOURCE)
    smiles = sample["reaction_smiles"].tolist()

    print(f"\n--- mapping + template extraction on {len(smiles)} reactions ---")
    mappings = mapper.map_reactions_batch(smiles)

    mapped = templated = 0
    templates = {}
    for m in mappings:
        if not m:
            continue
        mapped += 1
        t = mapper.extract_template(m["mapped_smiles"])
        if t and t.get("retro_template"):
            templated += 1
            templates[t["retro_template"]] = templates.get(t["retro_template"], 0) + 1

    print(f"mapped      {mapped}/{len(smiles)}")
    print(f"templated   {templated}/{mapped}"
          f"  ({templated / mapped:.1%})" if mapped else "templated   n/a")
    print(f"unique      {len(templates)}")

    if hasattr(mapper, "template_failures") and mapper.template_failures:
        print("\nfailure reasons:")
        for reason, n in sorted(mapper.template_failures.items(),
                                key=lambda kv: -kv[1]):
            print(f"  {reason:28s} {n}")

    print("\n--- 5 most frequent templates (eyeball these) ---")
    for tpl, n in sorted(templates.items(), key=lambda kv: -kv[1])[:5]:
        print(f"  x{n}  {tpl[:150]}")

    print("\nPASS if templated/mapped is above 0.85 and the templates above "
          "look like real transformations.")


if __name__ == "__main__":
    main()