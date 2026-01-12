# pipeline/06_property_scoring.py

from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
import numpy as np

class PropertyScorer:
    """Compute property scores for reactions"""
    
    def __init__(self):
        # Load YaSAScore model for synthetic accessibility
        self.yasascore_model = self._load_yasascore()
        
    def compute_greenness_score(self, reaction_data):
        """Compute green chemistry score"""
        # Based on 12 principles of green chemistry
        
        score = 100.0  # Start with perfect score
        conditions = reaction_data.get('conditions', {}) or {}
        solvent = conditions.get('solvent') if isinstance(conditions, dict) else None
        catalyst = conditions.get('catalyst') if isinstance(conditions, dict) else None

        # Deduct points for hazardous solvents
        if solvent in ['DMF', 'DCM', 'chloroform']:
            score -= 20
        
        # Deduct points for heavy metal catalysts
        if catalyst:
            if any(metal in catalyst for metal in ['Pd', 'Pt', 'Rh', 'Ir']):
                score -= 15
        
        # Reward for water as solvent
        if solvent == 'water':
            score += 10
        
        # Reward for high atom economy
        atom_economy = self._compute_atom_economy(reaction_data)
        score += atom_economy * 0.3
        
        return max(0, min(100, score))
    
    def compute_complexity_score(self, molecule_smiles):
        """Compute molecular complexity using YaSAScore"""
        try:
            mol = Chem.MolFromSmiles(molecule_smiles)
            if mol is None:
                return None
            
            # Use YaSAScore for synthetic accessibility
            yasascore = self.yasascore_model.predict(mol)
            
            # Normalize to 0-100 scale
            complexity = yasascore * 10
            
            return complexity
        except Exception as e:
            print(f"Error computing complexity: {e}")
            return None
    
    def compute_selectivity_score(self, reaction_data):
        """Estimate regioselectivity/chemoselectivity"""
        # Based on template specificity and known selectivity patterns
        pass
    
    def _compute_atom_economy(self, reaction_data):
        """Calculate atom economy"""
        # (MW of desired product / MW of all reactants) * 100
        try:
            reactants = reaction_data.get('reactants', []) or []
            products = reaction_data.get('products', []) or []
            if not reactants or not products:
                return 50.0

            reactants_mw = 0.0
            for r in reactants:
                mol = Chem.MolFromSmiles(r)
                if mol:
                    reactants_mw += Descriptors.ExactMolWt(mol)

            prod_mw = 0.0
            molp = Chem.MolFromSmiles(products[0])
            if molp:
                prod_mw = Descriptors.ExactMolWt(molp)
            if reactants_mw == 0:
                return 50.0
            
            return (prod_mw / reactants_mw) * 100
        except:
            return 50.0  # Default
    
    def _load_yasascore(self):
        """Load YaSAScore model"""
        # Implementation using YaSAScore repository
        pass