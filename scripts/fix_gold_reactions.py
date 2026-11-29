#!/usr/bin/env python3
"""
scripts/fix_gold_reactions.py

Convert molecular formula gold answers to canonical SMILES for evaluation.
Fixes the build plan issue where gold answers use molecular formulas
instead of SMILES strings.
"""
import json
import sys
from pathlib import Path

try:
    from rdkit import Chem
except ImportError:
    print("RDKit not available - cannot convert formulas to SMILES")
    sys.exit(1)

# Common molecular formula to SMILES mapping
FORMULA_TO_SMILES = {
    'C6H5Br': 'c1ccccc1Br',       # Bromobenzene
    'C2H4': 'C=C',                 # Ethylene
    'C6H5C=C': 'C=CC1=CC=CC=C1',   # Styrene
    'C7H6O3': 'O=C(O)c1ccccc1O',   # Salicylic acid
    'C4H6O3': 'CC(=O)OC(C)=O',     # Acetic anhydride
    'C9H8O4': 'CC(=O)Oc1ccccc1C(=O)O',  # Aspirin
    'C6H6': 'c1ccccc1',            # Benzene
    'H2': '[H][H]',                # Hydrogen
    'C6H12': 'C1CCCCC1',           # Cyclohexane
}

def parse_molecular_formula(formula_str):
    """Convert a molecular formula string to SMILES using formula_map."""
    formula_str = formula_str.strip()
    return FORMULA_TO_SMILES.get(formula_str, None)

def fix_expert_queries(input_path, output_path):
    """Fix expert queries: convert molecular formula gold reactions to SMILES."""
    with open(input_path) as f:
        records = [json.loads(line) for line in f if line.strip()]

    fixed = []
    for rec in records:
        gold = rec.get('gold_reaction', '')
        if gold:
            # Try to convert molecular formulas to SMILES
            parts = gold.split('>>')
            if len(parts) == 2:
                reactants = parts[0].strip()
                products = parts[1].strip()
                
                rxn_smiles_r = parse_molecular_formula(reactants)
                rxn_smiles_p = parse_molecular_formula(products)
                
                if rxn_smiles_r and rxn_smiles_p:
                    rxn_smiles = rxn_smiles_r + '>>' + rxn_smiles_p
                    rec['gold_reaction'] = rxn_smiles
                    rec['reaction_smiles'] = rxn_smiles
                    print(f"Fixed {rec['query_id']}: {gold} -> {rxn_smiles}")
                else:
                    rec['reaction_smiles'] = gold
            else:
                rec['reaction_smiles'] = gold
        else:
            rec['reaction_smiles'] = rec.get('gold_reaction', '')
        fixed.append(rec)
    
    with open(output_path, 'w') as f:
        for rec in fixed:
            f.write(json.dumps(rec) + '\n')
    
    print(f"\nFixed {len(fixed)} expert queries -> {output_path}")
    return fixed

if __name__ == '__main__':
    input_path = 'data/processed/expert_queries.jsonl'
    output_path = 'data/processed/expert_queries.jsonl'
    fix_expert_queries(input_path, output_path)