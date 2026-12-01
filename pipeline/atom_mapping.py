# pipeline/atom_mapping.py

"""Atom mapping and template extraction pipeline stage (§2.6 stage 3-4).

Performs atom mapping using RXNMapper and template extraction using rdchiral.
Stages 3 and 4 of the KG pipeline.
"""

from rxnmapper import RXNMapper
try:
    from chython import ReactionContainer
    CHYTHON_AVAILABLE = True
except ImportError:
    CHYTHON_AVAILABLE = False
    ReactionContainer = None
import re
import logging

logger = logging.getLogger(__name__)


class AtomMapper:
    """Perform atom mapping and template extraction"""

    def __init__(self, n_jobs=4):
        self.rxn_mapper = RXNMapper()
        self.n_jobs = n_jobs

    def map_reaction(self, reaction_smiles):
        """Perform atom-to-atom mapping on a single reaction SMILES.
        
        Args:
            reaction_smiles: Reaction SMILES string (reactants>>products)
            
        Returns:
            Dict with mapped_smiles, confidence, mapping or None on failure
        """
        try:
            results = self.rxn_mapper.get_attention_guided_atom_maps([reaction_smiles])
            
            if results and len(results) > 0 and results[0]:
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
        """Extract reaction template using Chython
        
        Args:
            mapped_smiles: Atom-mapped reaction SMILES from RXNMapper
            radius: Template radius for rdchiral
            
        Returns:
            Dict with template SMARTS, retro_template, radius or None
        """
        if not CHYTHON_AVAILABLE:
            logger.warning("chython not available, skipping template extraction")
            return None
        try:
            if not mapped_smiles or not isinstance(mapped_smiles, str):
                return None

            # Parse mapped reaction using Chython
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
            logger.debug(f"Template extraction skipped (invalid rxn): {type(e).__name__}: {e}")
            return None

    def extract_templates_batch(self, mapped_smiles_list, radius=1):
        """Parallelize template extraction"""
        templates = []
        for mapped_smiles in mapped_smiles_list:
            template = self.extract_template(mapped_smiles, radius=radius)
            templates.append(template)
        return templates

    def _extract_mapping(self, mapped_smiles):
        """Extract atom mapping dictionary from mapped SMILES"""
        try:
            # Parse mapped reaction SMILES
            parts = mapped_smiles.split('>>')
            if len(parts) != 2:
                return {}

            reactants_str, products_str = parts

            # Parse atom mapping from atom-mapped SMILES
            # Format: [C:1][C:2]>>[C:2][C:1]
            atom_mapping = {}

            # Extract atom maps from reactants
            for token in re.findall(r'\[([A-Za-z]+):(\d+)\]', reactants_str):
                element, map_num = token
                atom_mapping[element] = int(map_num)

            # Extract atom maps from products
            for token in re.findall(r'\[([A-Za-z]+):(\d+)\]', products_str):
                element, map_num = token
                atom_mapping[element] = int(map_num)

            return atom_mapping
        except Exception as e:
            logger.debug(f"Error extracting atom mapping: {e}")
            return {}

    def _reverse_template(self, template):
        """Create retro-synthetic template by reversing reactants/products"""
        try:
            parts = template.split('>>')
            if len(parts) == 2:
                return f"{parts[1]}>>{parts[0]}"
            return template
        except Exception:
            return template