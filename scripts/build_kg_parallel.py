#!/usr/bin/env python3
"""
scripts/build_kg_parallel.py

Rebuild the ChemReact-KG from ALL available reaction sources using maximum
CPU parallelism (all cores). Neo4j is optional; if bolt://localhost:7687 is
unreachable it falls back to writing flat JSON/CSV artefacts instead.

Sources: USPTO-50k, mech-USPTO-31K, Open Reaction Database (all ord_data),
PMechDB, USPTO-MIT (if present), ChemSafetyBench, ChemBench.

Outputs:
  scripts/results/kg_build_report.json   (per-source T2 stats + timings)
  output/kg_reactions.jsonl              (all extracted reaction records)
  output/kg_molecules.jsonl              (unique canonical molecules)
  output/templates.csv                   (extracted reaction templates)

Run: python scripts/build_kg_parallel.py [--neo4j] [--workers N]
"""
import argparse
import csv
import json
import logging
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    stream=sys.stdout,
    force=True,
)
logger = logging.getLogger("build_kg_parallel")

from pipeline.data_extraction import DataExtractor
from pipeline.molecule_standardization import MoleculeStandardizer
from pipeline.kg_statistics import SourceStatistics, SOURCE_ORDER

RESULTS_DIR = Path("scripts/results")
OUTPUT_DIR = Path("output")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ═════════════════════════════════════════════════════════════════════════════
# Parallel ORD parsing worker (one file per task)
# ═════════════════════════════════════════════════════════════════════════════

def parse_ord_file(fpath):
    """Parse a single ORD .pb/.pb.gz file into reaction dicts."""
    from ord_schema import message_helpers
    from ord_schema.proto import dataset_pb2
    from google.protobuf.json_format import MessageToJson

    reactions = []
    try:
        ds = message_helpers.load_message(fpath, dataset_pb2.Dataset)
    except Exception as e:
        logger.debug("ORD load failed %s: %s", fpath, e)
        return reactions

    for reaction in ds.reactions:
        try:
            parsed = _parse_ord_reaction(reaction, MessageToJson)
            if parsed:
                reactions.append(parsed)
        except Exception:
            continue
    return reactions


def _parse_ord_reaction(reaction, message_to_json):
    rxn_json = json.loads(message_to_json(message=reaction))
    reaction_id = rxn_json.get("reactionId", f"ord_{json.dumps(rxn_json)[:40]}")

    reaction_name = None
    reaction_type = None
    for identifier in rxn_json.get("identifiers", []):
        if identifier.get("type") == "REACTION_TYPE":
            reaction_type = identifier.get("value")
            if not reaction_name:
                reaction_name = reaction_type
        elif identifier.get("type") == "CUSTOM" and not reaction_name:
            reaction_name = identifier.get("value")

    reactants, solvents, catalysts, reagents = [], [], [], []
    if "inputs" in rxn_json:
        for _, input_data in rxn_json["inputs"].items():
            for component in input_data.get("components", []):
                role = component.get("reaction_role") or "REACTANT"
                for identifier in component.get("identifiers", []):
                    if identifier.get("type") == "SMILES" and "value" in identifier:
                        smi = identifier["value"]
                        if role == "REACTANT":
                            reactants.append(smi)
                        elif role == "SOLVENT":
                            solvents.append(smi)
                        elif role == "CATALYST":
                            catalysts.append(smi)
                        else:
                            reagents.append(smi)
                        break

    products = []
    if "outcomes" in rxn_json:
        for outcome in rxn_json["outcomes"]:
            for product in outcome.get("products", []):
                for identifier in product.get("identifiers", []):
                    if identifier.get("type") == "SMILES" and "value" in identifier:
                        products.append(identifier["value"])
                        break

    if not reactants or not products:
        return None

    conditions = rxn_json.get("conditions", {})
    temperature, pressure = None, None
    if "temperature" in conditions:
        td = conditions["temperature"].get("setpoint", {})
        if "value" in td:
            temperature = {"value": td["value"], "units": td.get("units", "CELSIUS")}
    if "pressure" in conditions:
        pd_ = conditions["pressure"].get("setpoint", {})
        if "value" in pd_:
            pressure = {"value": pd_["value"], "units": pd_.get("units", "BAR")}

    yield_value = None
    for outcome in rxn_json.get("outcomes", []):
        for product in outcome.get("products", []):
            for measurement in product.get("measurements", []):
                if "YIELD" in measurement.get("type", ""):
                    pct = measurement.get("percentage", {})
                    if "value" in pct:
                        yield_value = pct["value"]
                        break

    return {
        "reaction_id": reaction_id,
        "reaction_name": reaction_name,
        "reaction_type": reaction_type,
        "reaction_smiles": f"{'.'.join(reactants)}>>{'.'.join(products)}",
        "reactants": reactants,
        "products": products,
        "solvents": solvents,
        "catalysts": catalysts,
        "reagents": [[r] for r in reagents],
        "temperature": temperature,
        "pressure": pressure,
        "condition_text": rxn_json.get("notes", {}).get("procedure_details", ""),
        "yield": yield_value,
        "source": "ORD",
    }


# ═════════════════════════════════════════════════════════════════════════════
# Parallel molecule standardization worker
# ═════════════════════════════════════════════════════════════════════════════

def standardize_batch(smiles_batch):
    """Standardize a list of SMILES; return list of canonical (or None)."""
    from rdkit import Chem
    out = []
    for s in smiles_batch:
        if not s:
            out.append(None)
            continue
        try:
            m = Chem.MolFromSmiles(s)
            out.append(Chem.MolToSmiles(m) if m is not None else None)
        except Exception:
            out.append(None)
    return out


# ═════════════════════════════════════════════════════════════════════════════
# Build
# ═════════════════════════════════════════════════════════════════════════════

def build_kg(use_neo4j=False, workers=None):
    workers = workers or (os.cpu_count() or 8)
    logger.info("Starting parallel KG build (workers=%d, neo4j=%s)", workers, use_neo4j)
    t_all = time.time()

    extractor = DataExtractor()
    stats = SourceStatistics()

    # ── 1. Extract reactions from every source in parallel where possible ──
    t0 = time.time()
    all_reactions = []

    # ORD: parse all 546 files in parallel
    ord_files = []
    ord_dir = Path("data/processed/ord_data")
    if ord_dir.exists():
        ord_files = sorted(list(ord_dir.rglob("*.pb")) + list(ord_dir.rglob("*.pb.gz")))
    ord_reactions = []
    if ord_files:
        total_ord = len(ord_files)
        logger.info("Parsing %d ORD files with %d workers...", total_ord, workers)
        completed = 0
        last_log = time.time()
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {ex.submit(parse_ord_file, str(f)): f for f in ord_files}
            for fut in as_completed(futs):
                ord_reactions.extend(fut.result())
                completed += 1
                now = time.time()
                if completed % 25 == 0 or completed == total_ord or (now - last_log) > 5:
                    pct = completed / total_ord * 100
                    elapsed = now - t0
                    rate = completed / elapsed if elapsed > 0 else 0
                    eta = (total_ord - completed) / rate if rate > 0 else 0
                    logger.info(
                        "ORD progress: %d/%d (%.1f%%) | %d reactions so far | "
                        "%.1f files/s | ETA %.0fs",
                        completed, total_ord, pct, len(ord_reactions), rate, eta,
                    )
                    last_log = now
    logger.info("ORD: %d reactions (%.1fs)", len(ord_reactions), time.time() - t0)
    if ord_reactions:
        all_reactions.append(pd.DataFrame(ord_reactions))
    stats.update("Open Reaction Database", reactions=len(ord_reactions))

    # USPTO-50k
    t0 = time.time()
    uspto50k = extractor.extract_from_uspto_50k()
    logger.info("USPTO-50k: %d reactions (%.1fs)", len(uspto50k), time.time() - t0)
    all_reactions.append(uspto50k)
    stats.update("USPTO-50k", reactions=len(uspto50k))

    # mech-USPTO-31K
    t0 = time.time()
    mech = extractor.extract_from_mech_uspto_31k()
    logger.info("mech-USPTO-31K: %d reactions (%.1fs)", len(mech), time.time() - t0)
    all_reactions.append(mech)
    stats.update("mech-USPTO-31K", reactions=len(mech))

    # PMechDB
    t0 = time.time()
    pmechdb = extractor.extract_from_pmechdb()
    logger.info("PMechDB: %d reactions (%.1fs)", len(pmechdb), time.time() - t0)
    all_reactions.append(pmechdb)
    stats.update("PMechDB", reactions=len(pmechdb))

    # USPTO-MIT (if present)
    uspto_mit = extractor.extract_from_uspto_mit()
    if len(uspto_mit) > 0:
        all_reactions.append(uspto_mit)
        stats.update("USPTO-MIT", reactions=len(uspto_mit))
        logger.info("USPTO-MIT: %d reactions", len(uspto_mit))

    # ChemSafetyBench / ChemBench (usually 0 reactions)
    for name, fn in [("ChemSafetyBench", extractor.extract_from_chem_safety_bench),
                     ("ChemBench", extractor.extract_from_chembench)]:
        df = fn()
        if len(df) > 0:
            all_reactions.append(df)
            stats.update(name, reactions=len(df))
            logger.info("%s: %d reactions", name, len(df))

    batch = pd.concat(all_reactions, ignore_index=True) if all_reactions else pd.DataFrame()
    logger.info("Total extracted reactions: %d", len(batch))
    stats.save(str(RESULTS_DIR / "kg_t2_statistics.json"))

    # ── 2. Parallel molecule standardization ──
    t0 = time.time()
    smiles = set()
    for _, rxn in batch.iterrows():
        for fld in ("reactants", "products", "solvents", "catalysts"):
            for s in rxn.get(fld) or []:
                if s:
                    smiles.add(s)
        for item in rxn.get("reagents") or []:
            if isinstance(item, (list, tuple)) and item:
                if item[0]:
                    smiles.add(item[0])
            elif isinstance(item, str) and item:
                smiles.add(item)

    smiles_list = list(smiles)
    logger.info("Unique raw SMILES to standardize: %d", len(smiles_list))

    # Chunk for parallel standardization
    chunk = max(1, len(smiles_list) // (workers * 4) or 1)
    chunks = [smiles_list[i:i + chunk] for i in range(0, len(smiles_list), chunk)]

    canon_map = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(standardize_batch, c): i for i, c in enumerate(chunks)}
        total_chunks = len(chunks)
        completed = 0
        last_log = time.time()
        for fut in as_completed(futs):
            results = fut.result()
            idx = futs[fut]
            for s, c in zip(chunks[idx], results):
                canon_map[s] = c
            completed += 1
            now = time.time()
            if completed % 25 == 0 or completed == total_chunks or (now - last_log) > 5:
                pct = completed / total_chunks * 100
                elapsed = now - t0
                rate = completed / elapsed if elapsed > 0 else 0
                eta = (total_chunks - completed) / rate if rate > 0 else 0
                logger.info(
                    "Standardizing: %d/%d chunks (%.1f%%) | %.1f chunks/s | ETA %.0fs",
                    completed, total_chunks, pct, rate, eta,
                )
                last_log = now

    canonical = {s: c for s, c in canon_map.items() if c}
    logger.info("Canonical molecules: %d (%.1fs)", len(canonical), time.time() - t0)

    # ── 3. Write reaction records JSONL ──
    t0 = time.time()
    reactions_path = OUTPUT_DIR / "kg_reactions.jsonl"
    n_written = 0
    total_rows = len(batch)
    last_log = time.time()
    with open(reactions_path, "w", encoding="utf-8") as f:
        for i, (_, rxn) in enumerate(batch.iterrows(), 1):
            rec = rxn.to_dict()
            # convert lists to JSON-safe
            for k in ("reactants", "products", "solvents", "catalysts"):
                rec[k] = rec.get(k) or []
            rec["canonical_reactants"] = [canonical.get(s) for s in rec["reactants"] if s]
            rec["canonical_products"] = [canonical.get(s) for s in rec["products"] if s]
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1
            if i % 50000 == 0 or i == total_rows or (time.time() - last_log) > 5:
                pct = i / total_rows * 100 if total_rows else 100
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (total_rows - i) / rate if rate > 0 else 0
                logger.info(
                    "Writing reactions: %d/%d (%.1f%%) | %.1f rec/s | ETA %.0fs",
                    i, total_rows, pct, rate, eta,
                )
                last_log = time.time()
    logger.info("Wrote %d reaction records to %s (%.1fs)", n_written, reactions_path, time.time() - t0)

    # ── 4. Write unique molecules JSONL ──
    t0 = time.time()
    molecules_path = OUTPUT_DIR / "kg_molecules.jsonl"
    n_mol = 0
    total_mols = len(canonical)
    last_log = time.time()
    with open(molecules_path, "w", encoding="utf-8") as f:
        for i, (smi, can) in enumerate(canonical.items(), 1):
            f.write(json.dumps({"smiles": smi, "canonical": can}, ensure_ascii=False) + "\n")
            n_mol += 1
            if i % 50000 == 0 or i == total_mols or (time.time() - last_log) > 5:
                pct = i / total_mols * 100 if total_mols else 100
                elapsed = time.time() - t0
                rate = i / elapsed if elapsed > 0 else 0
                eta = (total_mols - i) / rate if rate > 0 else 0
                logger.info(
                    "Writing molecules: %d/%d (%.1f%%) | %.1f rec/s | ETA %.0fs",
                    i, total_mols, pct, rate, eta,
                )
                last_log = time.time()
    logger.info("Wrote %d molecule records to %s (%.1fs)", n_mol, molecules_path, time.time() - t0)

    # ── 5. Per-source molecule/edge counts (T2 refinement) ──
    t0 = time.time()
    src_mols = {s: set() for s in SOURCE_ORDER}
    src_edges = {s: 0 for s in SOURCE_ORDER}
    src_steps = {s: 0 for s in SOURCE_ORDER}
    src_name_map = {"ORD": "Open Reaction Database"}
    for i, (_, rxn) in enumerate(batch.iterrows(), 1):
        src = src_name_map.get(rxn.get("source", "UNK"), rxn.get("source", "UNK"))
        if src not in src_mols:
            src_mols[src] = set()
            src_edges[src] = 0
        for fld in ("reactants", "products", "solvents", "catalysts"):
            for s in rxn.get(fld) or []:
                c = canonical.get(s)
                if c:
                    src_mols[src].add(c)
            src_edges[src] += len(rxn.get(fld) or [])
        for item in rxn.get("reagents") or []:
            if isinstance(item, (list, tuple)) and item:
                c = canonical.get(item[0])
                if c:
                    src_mols[src].add(c)
        # mechanism steps
        if rxn.get("mechanistic_step"):
            src_steps[src] += 1
        msteps = rxn.get("mechanistic_steps")
        if msteps is None:
            msteps = rxn.get("mechanistic_label")
        if msteps:
            if isinstance(msteps, str):
                try:
                    import ast as _ast
                    msteps = _ast.literal_eval(msteps)
                except Exception:
                    msteps = None
            if msteps:
                try:
                    src_steps[src] += len(msteps)
                except TypeError:
                    src_steps[src] += 1
        if i % 100000 == 0 or i == len(batch) or (time.time() - last_log) > 5:
            pct = i / len(batch) * 100 if len(batch) else 100
            elapsed = time.time() - t0
            rate = i / elapsed if elapsed > 0 else 0
            eta = (len(batch) - i) / rate if rate > 0 else 0
            logger.info(
                "T2 counting: %d/%d reactions (%.1f%%) | %.1f rec/s | ETA %.0fs",
                i, len(batch), pct, rate, eta,
            )
            last_log = time.time()

    for src in SOURCE_ORDER:
        if src in src_mols:
            stats.update(
                src,
                molecule_nodes=len(src_mols[src]),
                mechanism_step_nodes=src_steps.get(src, 0),
                edges=src_edges.get(src, 0),
            )
    stats.save(str(RESULTS_DIR / "kg_t2_statistics.json"))
    logger.info("Refined per-source mol/edge counts (%.1fs)", time.time() - t0)

    # ── 6. Optional Neo4j population ──
    if use_neo4j:
        try:
            from pipeline.graph_population import GraphPopulator
            pop = GraphPopulator(uri="bolt://localhost:7687", user="neo4j", password="password")
            pop.create_constraints()
            bs = 500
            for i in range(0, len(batch), bs):
                pop.populate_reactions(batch.iloc[i:i + bs])
            pop.create_similarity_edges(threshold=0.7)
            pop.close()
            logger.info("Neo4j population complete")
        except Exception as e:
            logger.warning("Neo4j unavailable (%s); skipping graph population", e)

    # ── 7. Templates CSV (from atom mapping is skipped here; write empty header) ──
    templates_path = OUTPUT_DIR / "templates.csv"
    with open(templates_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["template_id", "template", "retro_template", "frequency"])

    report = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "workers": workers,
        "neo4j": use_neo4j,
        "elapsed_seconds": round(time.time() - t_all, 1),
        "total_reactions": len(batch),
        "total_molecules": len(canonical),
        "sources": [r.to_dict() for r in stats.get_all()],
        "outputs": {
            "reactions": str(reactions_path),
            "molecules": str(molecules_path),
            "templates": str(templates_path),
            "statistics": str(RESULTS_DIR / "kg_t2_statistics.json"),
        },
    }
    with open(RESULTS_DIR / "kg_build_report.json", "w") as f:
        json.dump(report, f, indent=2)

    logger.info("=" * 60)
    logger.info("KG BUILD COMPLETE in %.1fs", time.time() - t_all)
    logger.info("Reactions: %d | Molecules: %d", len(batch), len(canonical))
    for r in stats.get_all():
        logger.info("  %s: rxn=%d mols=%d edges=%d", r.source, r.reactions, r.molecule_nodes, r.edges)
    logger.info("Report: %s", RESULTS_DIR / "kg_build_report.json")
    return report


def main():
    ap = argparse.ArgumentParser(description="Parallel ChemReact-KG rebuild")
    ap.add_argument("--neo4j", action="store_true", help="Also populate Neo4j (requires bolt://localhost:7687)")
    ap.add_argument("--workers", type=int, default=None, help="Number of worker processes (default: all cores)")
    args = ap.parse_args()
    build_kg(use_neo4j=args.neo4j, workers=args.workers)


if __name__ == "__main__":
    main()
