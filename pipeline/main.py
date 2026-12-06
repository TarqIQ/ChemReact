# pipeline/main.py

"""ChemReact-KG construction pipeline orchestrator (§2.6).

Runs the 8-stage pipeline with per-stage T1 accounting and per-source T2 statistics.
Each stage reports: input count, output count, lost, main reasons for loss.
"""

import logging
import json
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional

from pipeline.kg_accounting import PipelineAccounting
from pipeline.kg_statistics import SourceStatistics, SOURCE_LICENCES

from pipeline.data_extraction import DataExtractor
from pipeline.molecule_standardization import MoleculeStandardizer
from pipeline.atom_mapping import AtomMapper
from pipeline.mechanism_classification import MechanismClassifier
from pipeline.condition_annotation import ConditionAnnotator
from pipeline.property_scoring import PropertyScorer
from pipeline.graph_population import GraphPopulator
from pipeline.data_extraction import canonical_reaction_key

from rdkit import Chem
from rdkit import RDLogger

logger = logging.getLogger(__name__)
RDLogger.DisableLog("rdApp.*")




def build_chemreact_kg(
    batch_size: int = 1000,
    molecules_batch_size: int = 500,
    reactions_batch_size: int = 100,
    accounting_log_path: Optional[str] = "logs/pipeline_accounting.json",
    statistics_path: Optional[str] = "output/kg_statistics.json",
) -> Dict:
    """
    Complete pipeline to build ChemReact-KG with batching support and T1/T2 accounting.

    Args:
        batch_size: Number of reactions to extract/process per iteration (0 = no limit)
        molecules_batch_size: Number of molecules to standardize per batch
        reactions_batch_size: Number of reactions to write to Neo4j per batch
        accounting_log_path: Path to save T1 per-stage accounting
        statistics_path: Path to save T2 per-source statistics

    Returns:
        Dict with totals and paths to accounting/statistics reports
    """
    logger.info("Starting ChemReact-KG construction pipeline (§2.6)")

    # Initialize accounting and statistics
    acct = PipelineAccounting(log_path=accounting_log_path)
    stats = SourceStatistics()

    # Initialize pipeline components
    extractor = DataExtractor()
    standardizer = MoleculeStandardizer(n_jobs=1)
    mapper = AtomMapper(n_jobs=4)
    classifier = MechanismClassifier()
    annotator = ConditionAnnotator()
    scorer = PropertyScorer()
    populator = GraphPopulator(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password",
    )
    populator.create_constraints()

    total_reactions = 0
    total_molecules = set()
    all_templates: Dict = {}

    iteration = 0
    max_iterations = 1  # All sources load entirely in one batch; single iteration suffices

    while iteration < max_iterations:
        iteration += 1
        logger.info(f"Batch iteration {iteration}")

        # ── Stage 1: Parse to reaction SMILES, conditions, provenance ──
        ord_reactions = extractor.extract_from_ord(
            limit=batch_size if batch_size > 0 else None
        )
        uspto50k_reactions = extractor.extract_from_uspto_50k()
        mech_uspto_reactions = extractor.extract_from_mech_uspto_31k()
        chem_safety_reactions = extractor.extract_from_chem_safety_bench()
        chembench_reactions = extractor.extract_from_chembench()
        rxno_reactions = extractor.extract_from_rxno()
        chemspider_reactions = extractor.extract_from_chemspider()
        orgsyn_reactions = extractor.extract_from_organic_syntheses()
        pmechdb_reactions = extractor.extract_from_pmechdb()
        mech_index = {}
        for _, row in mech_uspto_reactions.iterrows():
            key = canonical_reaction_key(row.get("reaction_smiles"))
            if key:
                mech_index[key] = {
                    "steps": row.get("mechanism_steps"),
                    "mech_template": row.get("mechanism_template"),
                }
        logger.info("Mechanism index built: %d reactions", len(mech_index))


        uspto50k_reactions = extractor.extract_from_uspto_50k()

        uspto_keys = {
            k for k in (canonical_reaction_key(s)
                        for s in uspto50k_reactions["reaction_smiles"])
            if k
        }
        logger.info("USPTO-50k canonical keys: %d", len(uspto_keys))

        mech_uspto_reactions = extractor.extract_from_mech_uspto_31k(
            exclude_from_holdout=uspto_keys
        )
        batch_reactions = pd.concat(
            [
                ord_reactions,
                uspto50k_reactions,
                mech_uspto_reactions,
                chem_safety_reactions,
                chembench_reactions,
                rxno_reactions,
                chemspider_reactions,
                orgsyn_reactions,
                pmechdb_reactions,
            ],
            ignore_index=True,
        )

        acct.start(1, len(batch_reactions))
        if len(batch_reactions) == 0:
            acct.finish(1, 0, lost=0, reasons=["No more reactions to extract"])
            logger.info("No more reactions to extract. Ending batch loop.")
            break

        # Track per-source counts for T2
        for source in [
            "ORD",
            "USPTO-50k",
            "mech-USPTO-31K",
            "ChemSafetyBench",
            "ChemBench",
            "RXNO",
            "ChemSpider",
            "Organic Syntheses",
            "PMechDB",
        ]:
            source_df = batch_reactions[batch_reactions.get("source", "") == source]
            if not source_df.empty:
                stats.update(source, reactions=len(source_df))

        total_reactions += len(batch_reactions)
        logger.info(
            f"Extracted {len(batch_reactions)} reactions (total: {total_reactions})"
        )
        acct.finish(1, len(batch_reactions), lost=0)

        # Save T2 stats after stage 1 so we have partial results even if pipeline times out
        stats.save(statistics_path)



        # ── Stage 2: Standardise structures (ChEMBL pipeline + RDKit) ──
        logger.info("Stage 2: Standardizing molecules")
        batch_smiles: List[str] = []
        for _, rxn in batch_reactions.iterrows():
            batch_smiles.extend(rxn.get("reactants", []) or [])
            batch_smiles.extend(rxn.get("products", []) or [])
            batch_smiles.extend(rxn.get("solvents", []) or [])
            batch_smiles.extend(rxn.get("catalysts", []) or [])
            for item in rxn.get("reagents", []) or []:
                if isinstance(item, (list, tuple)) and len(item) > 0:
                    batch_smiles.append(item[0])

        batch_smiles = list(set(batch_smiles))
        acct.start(2, len(batch_smiles))

        canonical_smiles = standardizer.standardize_smiles_batch(batch_smiles)
        canonical_smiles = [s for s in canonical_smiles if s]
        properties_list = standardizer.compute_properties_batch(canonical_smiles)

        batch_molecules = pd.DataFrame(
            [{"smiles": s, **p} for s, p in zip(canonical_smiles, properties_list) if p is not None]
        )

        lost_mols = len(batch_smiles) - len(batch_molecules)
        reasons = []
        if lost_mols > 0:
            reasons.append(f"{lost_mols} SMILES failed RDKit parsing/canonicalization")

        for _, mol in batch_molecules.iterrows():
            total_molecules.add(mol["smiles"])

        acct.finish(
            2,
            len(batch_molecules),
            lost=lost_mols,
            reasons=reasons,
            details={"unique_molecules_total": len(total_molecules)},
        )

        # Write molecules to Neo4j in sub-batches
        for i in range(0, len(batch_molecules), molecules_batch_size):
            mol_subbatch = batch_molecules.iloc[i : i + molecules_batch_size]
            populator.populate_molecules(mol_subbatch)

        # ── Stage 3: Atom-map with RXNMapper; record confidence ──
        logger.info("Stage 3: Atom mapping and template extraction")
        reaction_smiles_list = batch_reactions["reaction_smiles"].tolist()
        acct.start(3, len(reaction_smiles_list))

        map_batch_size = 50
        batch_mapped_reactions = []
        mapping_failures = 0
        low_confidence = 0

        for i in range(0, len(reaction_smiles_list), map_batch_size):
            subbatch = reaction_smiles_list[i : i + map_batch_size]
            mappings = mapper.map_reactions_batch(subbatch)

            for rxn_idx, mapping in enumerate(mappings):
                if not mapping:
                    mapping_failures += 1
                    continue

                if mapping.get("confidence", 0) < 0.7:
                    low_confidence += 1

                template = mapper.extract_template(mapping["mapped_smiles"])
                rxn = batch_reactions.iloc[i + rxn_idx].copy()
                rxn["mapped_smiles"] = mapping["mapped_smiles"]
                rxn["mapping_confidence"] = mapping.get("confidence", 0.0)

                if template:
                    template_id = template.get("template", "")
                    if template_id and template_id not in all_templates:
                        all_templates[template_id] = {
                            "template": template.get("template", ""),
                            "retro_template": template.get("retro_template", ""),
                            "frequency": 0,
                        }
                    if template_id:
                        all_templates[template_id]["frequency"] += 1
                        rxn["template_id"] = template_id
                else:
                    rxn["template_id"] = None

                batch_mapped_reactions.append(rxn)

        mapped_count = len(batch_mapped_reactions)
        lost_map = len(reaction_smiles_list) - mapped_count
        map_reasons = []
        if mapping_failures > 0:
            map_reasons.append(f"{mapping_failures} reactions failed atom mapping")
        if low_confidence > 0:
            map_reasons.append(f"{low_confidence} reactions below confidence threshold 0.7")

        acct.finish(
            3,
            mapped_count,
            lost=lost_map,
            reasons=map_reasons,
            details={"low_confidence_count": low_confidence},
        )
        logger.info(f"Mapped {mapped_count} reactions")

        # ── Stage 4: Extract templates with rdchiral; log failure taxonomy ──
        acct.start(4, mapped_count)
        template_failures = 0
        failure_taxonomy = {
            "mapping_ambiguity": 0,
            "multi_component": 0,
            "no_atom_change": 0,
        }

        for rxn in batch_mapped_reactions:
            if not rxn.get("mapped_smiles"):
                template_failures += 1
                failure_taxonomy["mapping_ambiguity"] += 1
                continue
            # Template already extracted in stage 3 via mapper.extract_template
            # Track failures where template is None
            if rxn.get("template_id") is None:
                template_failures += 1
                # Classify failure reason
                reactants = rxn.get("reactants", [])
                products = rxn.get("products", [])
                if len(reactants) + len(products) > 3:
                    failure_taxonomy["multi_component"] += 1
                elif len(set(reactants + products)) <= 1:
                    failure_taxonomy["no_atom_change"] += 1
                else:
                    failure_taxonomy["mapping_ambiguity"] += 1

        acct.finish(
            4,
            mapped_count - template_failures,
            lost=template_failures,
            reasons=[f"{template_failures} reactions failed template extraction"],
            details={"failure_taxonomy": failure_taxonomy},
        )
        logger.info(f"Template extraction: {mapped_count - template_failures} succeeded, {template_failures} failed")

        # ── Stage 5: Classify (RXNO) and assign roles (ChEBI) ──
        batch_mapped_df = pd.DataFrame(batch_mapped_reactions) if batch_mapped_reactions else pd.DataFrame()
        acct.start(5, len(batch_mapped_df))

        classified_count = 0
        if len(batch_mapped_df) > 0:
            if "mechanism_type" not in batch_mapped_df.columns:
                batch_mapped_df["mechanism_type"] = None
            if "mechanism_confidence" not in batch_mapped_df.columns:
                batch_mapped_df["mechanism_confidence"] = None

            for idx, rxn in batch_mapped_df.iterrows():
                mechanism = classifier.classify_mechanism(
                    rxn["reaction_smiles"], rxn.get("mapped_smiles")
                )
                if isinstance(mechanism, dict):
                    batch_mapped_df.at[idx, "mechanism_type"] = mechanism.get("mechanism")
                    batch_mapped_df.at[idx, "mechanism_confidence"] = mechanism.get("confidence")
                else:
                    batch_mapped_df.at[idx, "mechanism_type"] = mechanism
                classified_count += 1

        acct.finish(
            5,
            classified_count,
            lost=len(batch_mapped_df) - classified_count,
            reasons=[] if classified_count == len(batch_mapped_df) else ["Mechanism model unavailable"],
        )

        # ── Stage 6: Attach mechanistic steps ──
        # acct.start(6, classified_count)
        # # Mechanism attachment: where a mechanism-source match exists (mech-USPTO-31K)
        # mechanism_attached = 0
        # stats.update("mech-USPTO-31K", mechanism_step_nodes=mechanism_attached)

        # acct.finish(
        #     6,
        #     mechanism_attached,
        #     lost=classified_count - mechanism_attached,
        #     reasons=["No mechanism-source match available for most reactions"],
        # )

        acct.start(6, classified_count)
        mechanism_attached = 0
        mechanism_step_nodes = 0

        if "mechanism_steps" not in batch_mapped_df.columns:
            batch_mapped_df["mechanism_steps"] = None

        for idx, rxn in batch_mapped_df.iterrows():
            hit = mech_index.get(canonical_reaction_key(rxn.get("reaction_smiles")))
            if not hit or not hit["steps"]:
                continue
            batch_mapped_df.at[idx, "mechanism_steps"] = hit["steps"]
            mechanism_attached += 1
            mechanism_step_nodes += len(hit["steps"])

        stats.update("mech-USPTO-31K", mechanism_step_nodes=mechanism_step_nodes)

        unmatched = classified_count - mechanism_attached
        acct.finish(
            6,
            mechanism_attached,
            lost=unmatched,
            reasons=[
                f"{unmatched} reactions have no mech-USPTO-31K counterpart "
                f"(index holds {len(mech_index)} mechanism-annotated reactions)"
            ],
            details={"mechanism_step_nodes": mechanism_step_nodes},
        )
        logger.info(
            "Stage 6: %d reactions annotated, %d mechanism-step nodes",
            mechanism_attached, mechanism_step_nodes,
        )

        # ── Stage 7: Deduplicate by mapped-reaction hash ──
        acct.start(7, len(batch_mapped_df))
        deduped_df = batch_mapped_df.drop_duplicates(subset=["mapped_smiles"], keep="first")
        dedup_lost = len(batch_mapped_df) - len(deduped_df)

        acct.finish(
            7,
            len(deduped_df),
            lost=dedup_lost,
            reasons=[f"{dedup_lost} duplicate reactions removed by mapped-reaction hash"],
        )
        logger.info(f"After dedup: {len(deduped_df)} unique reactions")

        # ── Stage 8: Materialise in Neo4j; record per-source node and edge counts ──
        acct.start(8, len(deduped_df))
        for i in range(0, len(deduped_df), reactions_batch_size):
            rxn_subbatch = deduped_df.iloc[i : i + reactions_batch_size]
            populator.populate_reactions(rxn_subbatch)

        # Compute edges: reactant + product + solvent + catalyst links per reaction
        edge_count = 0
        for _, rxn in deduped_df.iterrows():
            edge_count += len(rxn.get("reactants", []) or [])
            edge_count += len(rxn.get("products", []) or [])
            edge_count += len(rxn.get("solvents", []) or [])
            edge_count += len(rxn.get("catalysts", []) or [])

        acct.finish(
            8,
            len(deduped_df),
            lost=0,
            reasons=[],
            details={
                "reaction_nodes": len(deduped_df),
                "molecule_nodes": len(total_molecules),
                "estimated_edges": edge_count,
                "templates": len(all_templates),
            },
        )
        logger.info(f"Wrote {len(deduped_df)} reactions to Neo4j")

        # Break if batch_size is 0 (process everything in one iteration)
        if batch_size <= 0:
            break

    # Final: create similarity edges once
    logger.info("Creating similarity edges")
    populator.create_similarity_edges(threshold=0.7)

    # Write templates
    if all_templates:
        templates_df = pd.DataFrame.from_dict(all_templates, orient="index").reset_index()
        templates_df.columns = ["template_id"] + list(templates_df.columns[1:])
        templates_df.to_csv("output/templates.csv", index=False)
        logger.info(f"Extracted {len(templates_df)} unique templates")

    populator.close()

    # Save T1 and T2 reports
    acct.save(accounting_log_path)
    stats.save(statistics_path)

    result = {
        "total_reactions": total_reactions,
        "total_molecules": len(total_molecules),
        "total_templates": len(all_templates),
        "accounting_path": accounting_log_path,
        "statistics_path": statistics_path,
    }
    logger.info(f"ChemReact-KG construction complete: {result}")
    return result


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    stats = build_chemreact_kg(batch_size=1000, molecules_batch_size=500, reactions_batch_size=100)
    print(f"KG Statistics: {stats}")
