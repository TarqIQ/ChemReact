# evaluation/metrics.py

from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
import numpy as np

class ChemicalMetrics:
    """Chemical-specific evaluation metrics"""
    
    @staticmethod
    def tanimoto_similarity(smiles1, smiles2):
        """Compute Tanimoto similarity between molecules"""
        mol1 = Chem.MolFromSmiles(smiles1)
        mol2 = Chem.MolFromSmiles(smiles2)
        
        if mol1 is None or mol2 is None:
            return 0.0
        
        fp1 = AllChem.GetMorganFingerprintAsBitVect(mol1, 2, 2048)
        fp2 = AllChem.GetMorganFingerprintAsBitVect(mol2, 2, 2048)
        
        return DataStructs.TanimotoSimilarity(fp1, fp2)
    
    @staticmethod
    def template_accuracy(predicted_template, true_template):
        """Check if predicted template matches ground truth"""
        return predicted_template == true_template
    
    @staticmethod
    def condition_overlap(predicted_conditions, true_conditions):
        """Compute overlap in reaction conditions"""
        overlap_score = 0.0
        
        # Solvent match
        if predicted_conditions.get('solvent') == true_conditions.get('solvent'):
            overlap_score += 0.3
        
        # Catalyst match
        if predicted_conditions.get('catalyst') == true_conditions.get('catalyst'):
            overlap_score += 0.3
        
        # Temperature within range
        if abs(predicted_conditions.get('temperature', 0) - true_conditions.get('temperature', 0)) < 10:
            overlap_score += 0.2
        
        # Time within range
        if abs(predicted_conditions.get('time', 0) - true_conditions.get('time', 0)) < 2:
            overlap_score += 0.2
        
        return overlap_score
    
    @staticmethod
    def greenness_score(conditions):
        """Compute greenness score for conditions"""
        # Based on green chemistry principles
        score = 100.0
        
        hazardous_solvents = ['DMF', 'DCM', 'chloroform', 'benzene']
        if conditions.get('solvent') in hazardous_solvents:
            score -= 30
        
        if conditions.get('solvent') == 'water':
            score += 20
        
        heavy_metals = ['Pd', 'Pt', 'Rh', 'Ir']
        if any(metal in str(conditions.get('catalyst', '')) for metal in heavy_metals):
            score -= 20
        
        return max(0, min(100, score))