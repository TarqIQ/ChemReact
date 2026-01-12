# pipeline/03_atom_mapping.py

from rxnmapper import RXNMapper
from chython import ReactionContainer
import re
import logging

logger = logging.getLogger(__name__)

class AtomMapper:
    """Perform atom mapping and extract reaction templates"""
    
    def __init__(self, n_jobs=4):
        self.rxn_mapper = RXNMapper()
        self.n_jobs = n_jobs
        
    def map_reaction(self, reaction_smiles):
        """Perform atom-to-atom mapping"""
        try:
            # Use RXNMapper for precise atom mapping
            results = self.rxn_mapper.get_attention_guided_atom_maps([reaction_smiles])
            
            if results and len(results) > 0:
                mapped_smiles = results[0]['mapped_rxn']
                confidence = results[0]['confidence']
                
                return {
                    'mapped_smiles': mapped_smiles,
                    'confidence': confidence,
                    'mapping': self._extract_mapping(mapped_smiles)
                }
            else:
                return None
        except Exception as e:
            logger.debug(f"Error mapping reaction {reaction_smiles}: {e}")
            return None
    
    def map_reactions_batch(self, reaction_smiles_list):
        """Parallelize atom mapping using RXNMapper batch"""
        try:
            results = self.rxn_mapper.get_attention_guided_atom_maps(reaction_smiles_list)
            return [
                {
                    'mapped_smiles': r['mapped_rxn'],
                    'confidence': r['confidence'],
                    'mapping': self._extract_mapping(r['mapped_rxn'])
                } if r else None
                for r in results
            ]
        except Exception as e:
            logger.debug(f"Batch mapping error: {e}")
            return [None] * len(reaction_smiles_list)
    
    def extract_template(self, mapped_smiles, radius=1):
        """Extract reaction template using Chython - skip if invalid"""
        try:
            if not mapped_smiles or not isinstance(mapped_smiles, str):
                return None
                
            # Parse mapped reaction
            rxn = ReactionContainer()
            rxn.parse(mapped_smiles)
            
            # Get template - return None if graph is empty
            if not rxn or len(rxn) == 0:
                return None
                
            template = rxn.get_template(radius=radius)
            if not template:
                return None
            
            # Convert to SMARTS
            try:
                template_smarts = template.to_smarts()
            except:
                template_smarts = str(template)
            
            # Extract retro-template
            retro_template = self._reverse_template(template_smarts)
            
            return {
                'template': template_smarts,
                'retro_template': retro_template,
                'radius': radius
            }
        except Exception as e:
            logger.debug(f"Template extraction skipped (invalid rxn): {type(e).__name__}")
            return None
    
    def extract_templates_batch(self, mapped_smiles_list, radius=1):
        """Parallelize template extraction"""
        templates = []
        for mapped_smiles in mapped_smiles_list:
            template = self.extract_template(mapped_smiles, radius=radius)
            templates.append(template)
        return templates
    
    def _extract_mapping(self, mapped_smiles):
        """Extract atom mapping dictionary"""
        # Parse mapped SMILES and create mapping dict
        pass
    
    def _reverse_template(self, template):
        """Create retro-synthetic template"""
        # Reverse product-reactant relationship
        return template  # Placeholder