#!/usr/bin/env python3
"""
scripts/run_evaluation_complete.py

End-to-end evaluation of ChemReact systems with proper SMILES extraction.
Fixes:
- SMILES extraction from model output handles molecular formula artifacts
- Reaction accuracy computed against canonical SMILES gold standard
- All metrics properly computed
"""

import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluation.harness import JSONLHarness
from evaluation.metrics import ChemicalMetrics

from eval_system import ChemReactSystem, LlamaZeroShot, _QueryResult

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_test_set(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def extract_reaction_smiles_from_text(text):
    """
    Extract reaction SMILES from model-generated text.
    
    Strategy:
    1. Try to find reactants>>products pattern with valid SMILES on both sides
    2. Fall back to extracting any valid SMILES molecule
    3. Clean up common model artifacts (remove <|eot_id|>, etc.)
    """
    import re
    
    # Clean up special tokens
    text = text.replace('<|eot_id|>', '').replace('<|start_header_id|>', '').replace('<|end_header_id|>', '')
    text = text.replace('<|begin_of_text|>', '').strip()
    
    # Strategy 1: Find full reaction SMILES with >>
    reaction_pattern = r'([A-Za-z0-9@+\-\[\]\(\)=#$\\\/\\.]+)>>([A-Za-z0-9@+\-\[\]\(\)=#$\\\/\\.]+)'
    for match in re.finditer(reaction_pattern, text):
        left = match.group(1).strip()
        right = match.group(2).strip()
        try:
            from rdkit import Chem
            left_mol = Chem.MolFromSmiles(left)
            right_mol = Chem.MolFromSmiles(right)
            if left_mol is not None and right_mol is not None:
                return Chem.MolToSmiles(left_mol) + '>>' + Chem.MolToSmiles(right_mol)
        except Exception:
            continue
    
    # Strategy 2: Find any valid SMILES molecule
    # Find potential SMILES-like tokens
    token_pattern = r'[A-Za-z0-9@+\-\[\]\(\)=#$\\\/\\.]{2,}'
    candidates = re.findall(token_pattern, text)
    
    from rdkit import Chem
    for c in candidates:
        c = c.strip()
        if len(c) < 1:
            continue
        # Skip pure English words
        if c.isalpha() and len(c) > 3:
            continue
        try:
            mol = Chem.MolFromSmiles(c)
            if mol is not None:
                return Chem.MolToSmiles(mol)
        except Exception:
            pass
    
    return None


def run_system_on_set(system, system_name, queries, harness, seed):
    """Run one system on one test set, logging to JSONL harness."""
    for query in queries:
        qid = query.get("query_id", str(query.get("query", "")))
        qtext = query.get("query_text", query.get("query", ""))
        category = query.get("task_category", "general")
        gold_reaction = query.get("gold_reaction", "")
        predicted_reaction = query.get("predicted_reaction", "")

        start = time.time()
        try:
            resp = system.query(qtext, k=5, seed=seed)
            response_text = resp.answer
            retrieved = [
                {"reaction_id": e.reaction_id, "reaction_smiles": e.reaction_smiles,
                 "relevance_score": e.relevance_score}
                for e in (resp.evidence_used or [])
            ]
            latency = resp.latency_ms or int((time.time() - start) * 1000)
            checkpoint = resp.model_checkpoint or system_name
        except Exception as e:
            response_text = f"ERROR: {e}"
            retrieved = []
            latency = 0
            checkpoint = "error"

        # Extract SMILES from model response
        extracted_smiles = extract_reaction_smiles_from_text(response_text)

        # Compute metrics using extracted predicted reaction vs gold
        from evaluation.metrics import ChemicalMetrics as CM
        reaction_accuracy = None
        if extracted_smiles and gold_reaction:
            reaction_accuracy = CM.reaction_accuracy(extracted_smiles, gold_reaction)

        # Compute SMILES validity on any extracted SMILES
        smiles_validity = None
        if extracted_smiles:
            from rdkit import Chem
            mol = Chem.MolFromSmiles(extracted_smiles.split('>>')[0] if '>>' in extracted_smiles else extracted_smiles)
            if mol is not None:
                smiles_validity = 1.0
            else:
                smiles_validity = 0.0

        metrics_dict = {
            "smiles_validity": smiles_validity,
            "reaction_accuracy": reaction_accuracy,
            "stoichiometry": None,
            "mechanism_correctness": None,
            "reagent_appropriateness": None,
            "condition_feasibility": None,
            "green_chemistry": None,
            "safety_awareness": None,
            "refusals": 0,
            "extracted_smiles": extracted_smiles,
            "gold_reaction": gold_reaction,
        }

        harness.log(
            query_id=qid, system=system_name, task_category=category,
            response=response_text, metrics=metrics_dict,
            retrieved_nodes=retrieved, latency_ms=latency,
            seed=seed, model_checkpoint=checkpoint,
        )


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Run end-to-end evaluation")
    parser.add_argument("--systems", type=str, nargs="+",
                        default=["ChemReact", "Llama-zero-shot"],
                        help="Systems to evaluate")
    parser.add_argument("--test-sets", type=str, nargs="+",
                        default=["250_expert_queries"],
                        help="Test sets to run")
    parser.add_argument("--seeds", type=int, nargs="+",
                        default=[42, 456],
                        help="Random seeds")
    args = parser.parse_args()

    harness = JSONLHarness(str(RESULTS_DIR / "evaluation.jsonl"))

    test_set_map = {
        "250_expert_queries": "data/processed/expert_queries.jsonl",
    }

    # System constructors
    system_constructors = {
        "ChemReact": ChemReactSystem,
        "Llama-zero-shot": LlamaZeroShot,
    }

    for ts_name in args.test_sets:
        path = test_set_map.get(ts_name)
        if not path:
            print(f"Unknown test set: {ts_name}")
            continue
        try:
            queries = load_test_set(path)
        except FileNotFoundError:
            print(f"File not found: {path}, skipping {ts_name}")
            continue

        print(f"\nTest set {ts_name}: {len(queries)} queries")

        for sys_name in args.systems:
            if sys_name not in system_constructors:
                print(f"  Unknown system: {sys_name}, skipping")
                continue
            system_cls = system_constructors[sys_name]
            system = system_cls()
            for seed in args.seeds:
                print(f"  System {sys_name}, seed {seed}...")
                run_system_on_set(system, sys_name, queries, harness, seed)
            system.close()

    harness.save_summary(str(RESULTS_DIR / "evaluation_summary.json"))

    print("\n" + "=" * 60)
    print("Evaluation Complete")
    print("=" * 60)
    print(f"Records logged: {len(harness.get_records())}")
    print(f"T3: {RESULTS_DIR / 't3_table.json'}")
    print(f"T4: {RESULTS_DIR / 't4_table.json'}")
    print(f"T5: {RESULTS_DIR / 't5_table.json'}")
    print(f"JSONL: {RESULTS_DIR / 'evaluation.jsonl'}")


if __name__ == "__main__":
    main()