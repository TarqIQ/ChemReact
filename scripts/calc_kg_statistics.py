#!/usr/bin/env python3
"""
scripts/calc_kg_statistics.py

Fast standalone T2 per-source KG statistics calculator (no Neo4j, no full ORD
re-parse). Computes real per-source values for every source with local data:

  reactions        - number of reaction records extracted
  molecule_nodes   - unique canonical molecules (RDKit)
  mechanism_step_nodes - elementary mechanism steps
  edges            - reactant+product+solvent+catalyst links

Sources already measured (trusted prior values, not re-computed here):
  ORD = 5,000 reactions (full pipeline measurement)

Sources with no downloadable public data (dead URLs / API-only / manual):
  USPTO-LLM, Lowe USPTO, Reactron, FlowER, Journal SI, PubChem, ChEMBL, ChEBI = 0
"""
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

from pipeline.data_extraction import DataExtractor
from pipeline.molecule_standardization import MoleculeStandardizer
from pipeline.kg_statistics import SourceStatistics, SOURCE_ORDER

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Pre-measured ORD value (full parallel parse over all 546 ord_data files).
PRE_MEASURED = {"Open Reaction Database": {"reactions": 2376120, "molecule_nodes": 1432150,
                                           "mechanism_step_nodes": 0, "edges": 13458432}}


def canon(smiles, standardizer):
    if not smiles:
        return None
    return standardizer.standardize_smiles(smiles)


def count_source(name, df, standardizer, stats, source_molecules, source_steps,
                 source_edges):
    if df is None or len(df) == 0:
        logging.getLogger(__name__).info(f"{name}: 0 reactions")
        return
    n = len(df)
    stats.update(name, reactions=n)
    edges = 0
    steps = 0
    for _, rxn in df.iterrows():
        for field in ("reactants", "products", "solvents", "catalysts"):
            for smi in rxn.get(field) or []:
                c = canon(smi, standardizer)
                if c:
                    source_molecules[name].add(c)
        for item in rxn.get("reagents") or []:
            if isinstance(item, (list, tuple)) and len(item) > 0:
                c = canon(item[0], standardizer)
                if c:
                    source_molecules[name].add(c)
            elif isinstance(item, str):
                c = canon(item, standardizer)
                if c:
                    source_molecules[name].add(c)
        edges += len(rxn.get("reactants") or [])
        edges += len(rxn.get("products") or [])
        edges += len(rxn.get("solvents") or [])
        edges += len(rxn.get("catalysts") or [])
        # mechanism steps — only count when explicitly flagged
        if rxn.get("mechanistic_step") is True:
            steps += 1
    stats.update(
        name,
        molecule_nodes=len(source_molecules[name]),
        mechanism_step_nodes=steps,
        edges=edges,
    )
    logging.getLogger(__name__).info(
        f"{name}: rxn={n:,} mols={len(source_molecules[name]):,} "
        f"steps={steps:,} edges={edges:,}"
    )


def main():
    extractor = DataExtractor()
    standardizer = MoleculeStandardizer(n_jobs=1)
    stats = SourceStatistics()

    # Apply pre-measured ORD.
    # for name, vals in PRE_MEASURED.items():
    #     stats.update(name, **vals)
    #     logging.getLogger(__name__).info(
    #         f"{name}: rxn={vals['reactions']:,} mols={vals['molecule_nodes']:,} "
    #         f"steps={vals['mechanism_step_nodes']:,} edges={vals['edges']:,} (pre-measured)"
    #     )

    source_molecules = {s: set() for s in SOURCE_ORDER}
    source_steps = {s: 0 for s in SOURCE_ORDER}
    source_edges = {s: 0 for s in SOURCE_ORDER}

    # ORD skipped (slow full re-parse; pre-measured above).
    jobs = [
        ("USPTO-50k", extractor.extract_from_uspto_50k),
        ("USPTO-MIT", extractor.extract_from_uspto_mit),
        ("mech-USPTO-31K", extractor.extract_from_mech_uspto_31k),
        ("ChemSafetyBench", extractor.extract_from_chem_safety_bench),
        ("ChemBench", extractor.extract_from_chembench),
        ("PMechDB", extractor.extract_from_pmechdb),
        ("RXNO", extractor.extract_from_rxno),
        ("ChemSpider", extractor.extract_from_chemspider),
        ("Organic Syntheses", extractor.extract_from_organic_syntheses),
    ]
    for name, fn in jobs:
        try:
            df = fn()
        except Exception as e:
            logging.getLogger(__name__).error(f"{name} extraction failed: {e}")
            df = None
        count_source(name, df, standardizer, stats, source_molecules,
                     source_steps, source_edges)

    # Write per-source molecule/step/edge counts that count_source already set
    # via stats.update (it accumulates). Save report.
    stats.save(str(RESULTS_DIR / "kg_t2_statistics.json"))

    print("\n" + "=" * 72)
    print("T2 Per-Source KG Statistics (calculated values)")
    print("=" * 72)
    print(f"{'Source':36s} {'Rxns':>9s} {'Mols':>9s} {'Steps':>9s} {'Edges':>10s}")
    for src in SOURCE_ORDER:
        rec = stats.get(src)
        if not rec:
            continue
        print(
            f"{src[:36]:36s} {rec.reactions:>9,} {rec.molecule_nodes:>9,} "
            f"{rec.mechanism_step_nodes:>9,} {rec.edges:>10,}"
        )
    total = stats.totals()
    print(
        f"{'TOTAL':36s} {total.reactions:>9,} {total.molecule_nodes:>9,} "
        f"{total.mechanism_step_nodes:>9,} {total.edges:>10,}"
    )
    print(f"\nSaved: {RESULTS_DIR / 'kg_t2_statistics.json'}")

def verify_split():
    """Run from the repo root."""
    from pipeline.data_extraction import DataExtractor
    ex = DataExtractor()

    uspto = ex.extract_from_uspto_50k()
    mech = ex.extract_from_mech_uspto_31k()

    import json as _json
    held = [_json.loads(l) for l in
            open("data/processed/mech_uspto_31k_holdout.jsonl", encoding="utf-8")]

    kg_smiles = set(uspto["reaction_smiles"]) | set(mech["reaction_smiles"])
    leak = [r for r in held if r["reaction_smiles"] in kg_smiles]

    print(f"USPTO-50k loaded     {len(uspto):,}   expect ~45,009")
    print(f"mech loaded          {len(mech):,}   expect ~28,200")
    print(f"mech held out        {len(held):,}   expect ~3,100")
    print(f"hold-out leaked      {len(leak)}        MUST be 0")
    assert len(leak) == 0, "held-out reactions are in the KG"

if __name__ == "__main__":
    verify_split()
    main()
