# pipeline/02_molecule_standardization.py

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
import json
import logging
from concurrent.futures import ProcessPoolExecutor

logger = logging.getLogger(__name__)


class MoleculeStandardizer:
    """Standardize molecular representations"""

    def __init__(self, n_jobs=1):
        self.n_jobs = n_jobs

    def standardize_smiles_batch(self, smiles_list):
        """Standardize SMILES sequentially (Windows-safe)"""
        results = [self.standardize_smiles(s) for s in smiles_list]
        return results

    def compute_properties_batch(self, smiles_list):
        """Compute properties sequentially (Windows-safe)"""
        results = [self.compute_properties(s) for s in smiles_list]
        return results

    def standardize_smiles(self, smiles):
        """Convert SMILES to canonical form"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            canonical_smiles = Chem.MolToSmiles(mol)
            return canonical_smiles
        except Exception as e:
            logger.debug(f"Error standardizing {smiles}: {e}")
            return None

    def name_to_smiles(self, name):
        """Convert IUPAC/common name to SMILES using OPSIN"""
        try:
            import subprocess
            result = subprocess.run(
                ['opsin', '-osmi', name],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if result.returncode == 0:
                smiles = result.stdout.strip()
                return self.standardize_smiles(smiles)
            return None
        except Exception as e:
            logger.debug(f"Error converting {name} to SMILES: {e}")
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
            'fingerprint': fingerprint,
        }
        return properties

    def _standardize_one(smiles):
        from pipeline.molecule_standardization import MoleculeStandardizer
        return MoleculeStandardizer().standardize_smiles(smiles)


    def standardize_smiles_batch(self, smiles_list):
        if self.n_jobs <= 1 or len(smiles_list) < 2000:
            return [self.standardize_smiles(s) for s in smiles_list]
        with ProcessPoolExecutor(max_workers=self.n_jobs) as pool:
            return list(pool.map(_standardize_one, smiles_list, chunksize=500))
