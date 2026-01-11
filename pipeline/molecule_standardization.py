# pipeline/02_molecule_standardization.py

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
import subprocess
import json
from multiprocessing import Pool
from functools import partial

class MoleculeStandardizer:
    """Standardize molecular representations"""
    
    def __init__(self, n_jobs=4):
        # rdMolStandardize is used differently - no Standardizer class
        # We'll use RDKit's built-in standardization functions
        self.n_jobs = n_jobs
        
    def standardize_smiles_batch(self, smiles_list):
        """Parallelize SMILES standardization"""
        with Pool(self.n_jobs) as pool:
            results = pool.map(self.standardize_smiles, smiles_list)
        return results
    
    def compute_properties_batch(self, smiles_list):
        """Parallelize property computation"""
        with Pool(self.n_jobs) as pool:
            results = pool.map(self.compute_properties, smiles_list)
        return results
    
    def standardize_smiles(self, smiles):
        """Convert SMILES to canonical form"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            # Get canonical SMILES (RDKit's built-in standardization)
            canonical_smiles = Chem.MolToSmiles(mol)
            
            return canonical_smiles
        except Exception as e:
            print(f"Error standardizing {smiles}: {e}")
            return None
    
    def name_to_smiles(self, name):
        """Convert IUPAC/common name to SMILES using OPSIN"""
        try:
            # Call OPSIN via subprocess
            result = subprocess.run(
                ['opsin', '-osmi', name],
                capture_output=True,
                text=True
            )
            
            if result.returncode == 0:
                smiles = result.stdout.strip()
                return self.standardize_smiles(smiles)
            else:
                return None
        except Exception as e:
            print(f"Error converting {name} to SMILES: {e}")
            return None
    
    def compute_properties(self, smiles):
        """Compute molecular properties"""
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
        fingerprint = list(fp.GetOnBits())

        properties = {
            'molecular_weight': Descriptors.ExactMolWt(mol),
            'logp': Descriptors.MolLogP(mol),
            'tpsa': Descriptors.TPSA(mol),
            'num_rotatable_bonds': Descriptors.NumRotatableBonds(mol),
            'num_hbd': Descriptors.NumHDonors(mol),
            'num_hba': Descriptors.NumHAcceptors(mol),
            'inchi': Chem.MolToInchi(mol),
            'inchikey': Chem.MolToInchiKey(mol),
            'formula': rdMolDescriptors.CalcMolFormula(mol),
            # Store fingerprint as list of on-bit indices for JSON/Neo4j compatibility
            'fingerprint': fingerprint
        }
        
        return properties