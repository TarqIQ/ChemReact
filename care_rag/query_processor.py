# care_rag/query_processor.py

from rdkit import Chem
from rdkit.Chem import AllChem
import re

class ChemicalQueryProcessor:
    """Process and parse chemical synthesis queries"""
    
    def __init__(self):
        self.query_types = {
            'forward_prediction': r'(?:predict|what is|outcome|product)',
            'retrosynthesis': r'(?:retrosynthesis|how to make|synthesis|prepare)',
            'condition_optimization': r'(?:optimize|improve|better conditions)',
            'mechanism': r'(?:mechanism|pathway|how does)',
            'reagent_selection': r'(?:reagent|catalyst|what.*use)'
        }
    
    def parse_query(self, query_text):
        """Parse natural language query"""
        
        # Determine query type
        query_type = self._classify_query_type(query_text)
        
        # Extract chemical entities
        molecules = self._extract_molecules(query_text)
        
        # Extract constraints
        constraints = self._extract_constraints(query_text)
        
        return {
            'query_type': query_type,
            'molecules': molecules,
            'constraints': constraints,
            'original_text': query_text
        }
    
    def _classify_query_type(self, text):
        """Classify query into task type"""
        for qtype, pattern in self.query_types.items():
            if re.search(pattern, text, re.IGNORECASE):
                return qtype
        return 'general'
    
    def _extract_molecules(self, text):
        """Extract SMILES, IUPAC names, or molecular identifiers"""
        molecules = []
        
        # Extract SMILES (basic pattern)
        smiles_pattern = r'([A-Z][A-Za-z0-9@+\-\[\]\(\)=#$]*)'
        smiles_matches = re.findall(smiles_pattern, text)
        
        for match in smiles_matches:
            mol = Chem.MolFromSmiles(match)
            if mol is not None:
                molecules.append({
                    'smiles': Chem.MolToSmiles(mol),
                    'source': 'smiles'
                })
        
        # Extract IUPAC names (would need NER model)
        # For now, use placeholder
        
        return molecules
    
    def _extract_constraints(self, text):
        """Extract synthesis constraints"""
        constraints = {
            'green': 'green' in text.lower() or 'sustainable' in text.lower(),
            'fast': 'fast' in text.lower() or 'quick' in text.lower(),
            'high_yield': 'high yield' in text.lower(),
            'scalable': 'scale' in text.lower(),
            'no_metals': 'metal-free' in text.lower()
        }
        
        return constraints