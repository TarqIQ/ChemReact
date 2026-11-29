#!/usr/bin/env python3
"""
scripts/measure_mechanism_uspto.py

Measure USPTO-50k top-k accuracy and mech-USPTO-31K hold-out step-wise match
(build plan §3.1, §3.5).

Uses the real ChemReact system (QLoRA-fine-tuned Llama-3.1-8B + CARE-RAG)
for forward reaction prediction and mechanism prediction.
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rdkit import Chem
from evaluation.metrics import ChemicalMetrics

from eval_system import ChemReactSystem

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def load_jsonl(path):
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def canonical_smiles(smiles):
    """Canonicalize a SMILES string using RDKit."""
    if not smiles:
        return None
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        return Chem.MolToSmiles(mol)
    except Exception:
        return None


def canonical_reaction(smiles):
    """Canonicalize a reaction SMILES by canonicalizing each side separately."""
    if not smiles or ">>" not in smiles:
        return canonical_smiles(smiles)
    parts = smiles.split(">>", 1)
    left = ".".join(
        sorted([canonical_smiles(s) for s in parts[0].split(".") if s.strip() and canonical_smiles(s)])
    )
    right = ".".join(
        sorted([canonical_smiles(s) for s in parts[1].split(".") if s.strip() and canonical_smiles(s)])
    )
    return f"{left}>>{right}" if left and right else None


def parse_reactants_from_text(text):
    """Extract reactant SMILES from model-generated text."""
    import re
    
    # Clean up special tokens
    text = text.replace("<|eot_id|>", "").replace("<|start_header_id|>", "").replace("<|end_header_id|>", "")
    text = text.replace("<|begin_of_text|>", "").strip()
    
    if not text:
        return []
    
    # Try to find reaction SMILES with >>
    reaction_pattern = r'([A-Za-z0-9@+\-\[\]\(\)=#$\\\/\\.]+)>>([A-Za-z0-9@+\-\[\]\(\)=#$\\\/\\.]+)'
    for match in re.finditer(reaction_pattern, text):
        left = match.group(1).strip()
        right = match.group(2).strip()
        try:
            from rdkit import Chem
            left_mol = Chem.MolFromSmiles(left)
            right_mol = Chem.MolFromSmiles(right)
            if left_mol is not None and right_mol is not None:
                return [Chem.MolToSmiles(left_mol) + "." + Chem.MolToSmiles(right_mol)]
        except Exception:
            continue
    
    # Fallback: try individual SMILES
    token_pattern = r'[A-Za-z0-9@+\-\[\]\(\)=#$\\\/\\.]{2,}'
    candidates = re.findall(token_pattern, text)
    
    from rdkit import Chem
    for c in candidates:
        c = c.strip()
        if len(c) < 1:
            continue
        if c.isalpha() and len(c) > 3:
            continue
        try:
            mol = Chem.MolFromSmiles(c)
            if mol is not None:
                return [Chem.MolToSmiles(mol)]
        except Exception:
            pass
    
    return []


def parse_mechanism_steps_from_text(text):
    """Extract elementary steps from model-generated text."""
    import re
    
    # Clean up special tokens
    text = text.replace("<|eot_id|>", "").replace("<|start_header_id|>", "").replace("<|end_header_id|>", "")
    text = text.replace("<|begin_of_text|>", "").strip()
    
    if not text:
        return []
    
    steps = []
    for line in text.split("\n"):
        line = line.strip()
        if not line:
            continue
        # Remove bullet points, numbers
        line = re.sub(r'^[\d\.\-\*]\s*', "", line)
        if ">>" in line or "→" in line:
            steps.append(line.strip())
    
    return steps[:10]  # Return up to 10 steps


def make_predict_fn(system):
    """Create a predict_fn for USPTO-50k top-k evaluation.
    
    Given a product SMILES, returns ranked list of predicted reactant sets.
    """
    def predict_fn(product_smiles):
        prompt = (
            f"Predict the reactants for the following product SMILES: {product_smiles}\n"
            "Provide the reactant SMILES only, separated by '.' if multiple reactants."
        )
        resp = system.query(prompt, k=5, seed=42)
        text = resp.answer
        reactants = parse_reactants_from_text(text)
        # Return as list of reactant sets (each set is a list of reactant SMILES)
        return [reactants]  # Single prediction set
    return predict_fn


def make_mechanism_fn(system):
    """Create a mechanism_fn for mech-USPTO-31K hold-out evaluation.
    
    Given a reaction SMILES, returns list of predicted elementary steps.
    """
    def mechanism_fn(reaction_smiles):
        prompt = (
            f"Predict the elementary steps for the following reaction mechanism: {reaction_smiles}\n"
            "Provide each step as a reaction SMILES, one per line."
        )
        resp = system.query(prompt, k=5, seed=42)
        text = resp.answer
        steps = parse_mechanism_steps_from_text(text)
        return steps
    return mechanism_fn


def measure_uspto_50k_topk(system_predict_fn, test_path, ks=(1, 3, 5, 10)):
    """Measure top-k accuracy on USPTO-50k test split.
    
    system_predict_fn: function(product_smiles) -> list of predicted reactant sets (ranked)
    """
    test = load_jsonl(test_path)
    results = {k: {"correct": 0, "total": 0} for k in ks}

    for rec in test:
        product = rec.get("product_smiles")
        gold_reactants = rec.get("reactants_smiles", [])
        if not product or not gold_reactants:
            continue

        predictions = system_predict_fn(product)  # ranked list of reactant sets
        gold_canonical = canonical_reaction(".".join(gold_reactants))

        for k in ks:
            top_k = predictions[:k]
            hit = False
            for pred in top_k:
                pred_canonical = canonical_reaction(".".join(pred))
                if pred_canonical == gold_canonical:
                    hit = True
                    break
            results[k]["total"] += 1
            if hit:
                results[k]["correct"] += 1

    output = {}
    for k in ks:
        total = results[k]["total"]
        correct = results[k]["correct"]
        output[f"top_{k}"] = {
            "accuracy": round(correct / total, 4) if total > 0 else 0.0,
            "correct": correct,
            "total": total,
        }
    return output


def measure_mechanism_holdout(system_mechanism_fn, holdout_path):
    """Measure step-wise mechanism correctness on mech-USPTO-31K hold-out.
    
    system_mechanism_fn: function(reaction_smiles) -> list of predicted elementary steps
    """
    test = load_jsonl(holdout_path)
    step_scores = []
    exact_match = 0
    total = 0

    for rec in test:
        rxn = rec.get("reaction_smiles")
        gold_steps = rec.get("mechanism_steps", [])
        if not rxn or not gold_steps:
            continue

        pred_steps = system_mechanism_fn(rxn) or []
        score = ChemicalMetrics.mechanism_correctness(pred_steps, gold_steps)
        step_scores.append(score)
        total += 1
        if score == 1.0:
            exact_match += 1

    mean_score = sum(step_scores) / len(step_scores) if step_scores else 0.0
    return {
        "mean_step_wise_match": round(mean_score, 4),
        "exact_match_rate": round(exact_match / total, 4) if total > 0 else 0.0,
        "n_reactions": total,
        "exact_matches": exact_match,
    }


def main():
    print("=" * 60)
    print("USPTO-50k Top-K + Mechanism Hold-Out Measurement (§3.1, §3.5)")
    print("=" * 60)

    # Initialize real ChemReact system
    print("\nInitializing ChemReact system (QLoRA + CARE-RAG)...")
    system = ChemReactSystem()

    try:
        # ---- USPTO-50k ----
        uspto_path = "data/processed/raw_test.jsonl"
        try:
            test = load_jsonl(uspto_path)
            print(f"\nUSPTO-50k test set: {len(test)} reactions")

            predict_fn = make_predict_fn(system)
            results = measure_uspto_50k_topk(predict_fn, uspto_path)

            out_path = RESULTS_DIR / "uspto_50k_topk.json"
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nUSPTO-50k results:")
            print(json.dumps(results, indent=2))
            print(f"Saved to {out_path}")
        except FileNotFoundError:
            print(f"\nUSPTO-50k file not found: {uspto_path}")

        # ---- Mechanism hold-out ----
        mech_path = "data/processed/mech_uspto_31k.jsonl"
        try:
            test = load_jsonl(mech_path)
            print(f"\nmech-USPTO-31K hold-out: {len(test)} reactions")

            mechanism_fn = make_mechanism_fn(system)
            results = measure_mechanism_holdout(mechanism_fn, mech_path)

            out_path = RESULTS_DIR / "mechanism_holdout.json"
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
            print(f"\nmech-USPTO-31K hold-out results:")
            print(json.dumps(results, indent=2))
            print(f"Saved to {out_path}")
        except FileNotFoundError:
            print(f"\nmech-USPTO-31K hold-out file not found: {mech_path}")

    finally:
        system.close()

    print("\n" + "=" * 60)
    print("Measurement complete.")
    print("=" * 60)


if __name__ == "__main__":
    main()