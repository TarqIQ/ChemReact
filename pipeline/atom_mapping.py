# pipeline/atom_mapping.py

"""Atom mapping and template extraction pipeline stage (§2.6 stage 3-4).

Performs atom mapping using RXNMapper and template extraction using rdchiral.
Stages 3 and 4 of the KG pipeline.
"""

from rxnmapper import RXNMapper
from rdchiral.template_extractor import extract_from_reaction
try:
    from chython import ReactionContainer
    CHYTHON_AVAILABLE = True
except ImportError:
    CHYTHON_AVAILABLE = False
    ReactionContainer = None
import re
import logging
# import ProcessPoolExecutor
import os
from concurrent.futures import ProcessPoolExecutor

N_WORKERS = min(32, os.cpu_count() or 8)

logger = logging.getLogger(__name__)


def _extract_one(mapped_smiles, radius=1):
    """Top-level so ProcessPoolExecutor can pickle it on Windows."""
    from rdchiral.template_extractor import extract_from_reaction
    if not mapped_smiles or ">" not in mapped_smiles:
        return None
    parts = mapped_smiles.split(">")
    reactants, products = parts[0], parts[-1]
    if ":" not in reactants or ":" not in products:
        return None
    try:
        out = extract_from_reaction(
            {"_id": 0, "reactants": reactants, "products": products}
        )
    except Exception:
        return None
    if not out or "reaction_smarts" not in out:
        return None
    retro = out["reaction_smarts"]
    fwd = ">>".join(reversed(retro.split(">>"))) if ">>" in retro else retro
    return {"template": fwd, "retro_template": retro, "radius": radius}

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

    # def extract_template(self, mapped_smiles, radius=1):
    #     """Extract reaction template using Chython
        
    #     Args:
    #         mapped_smiles: Atom-mapped reaction SMILES from RXNMapper
    #         radius: Template radius for rdchiral
            
    #     Returns:
    #         Dict with template SMARTS, retro_template, radius or None
    #     """
    #     if not CHYTHON_AVAILABLE:
    #         logger.warning("chython not available, skipping template extraction")
    #         return None
    #     try:
    #         if not mapped_smiles or not isinstance(mapped_smiles, str):
    #             return None

    #         # Parse mapped reaction using Chython
    #         rxn = ReactionContainer()
    #         rxn.parse(mapped_smiles)

    #         # Get template - return None if graph is empty
    #         if not rxn or len(rxn) == 0:
    #             return None

    #         template = rxn.get_template(radius=radius)
    #         if not template:
    #             return None

    #         # Convert to SMARTS
    #         try:
    #             template_smarts = template.to_smarts()
    #         except:
    #             template_smarts = str(template)

    #         # Extract retro-template
    #         retro_template = self._reverse_template(template_smarts)

    #         return {
    #             'template': template_smarts,
    #             'retro_template': retro_template,
    #             'radius': radius
    #         }
    #     except Exception as e:
    #         logger.debug(f"Template extraction skipped (invalid rxn): {type(e).__name__}: {e}")
    #         return None

    def extract_template(self, mapped_smiles, radius=1):
        """Extract a reaction template from atom-mapped reaction SMILES.

        rdchiral returns a RETRO template (products >> reactants).

        Returns dict with 'template', 'retro_template', 'radius', or None.
        """
        if not mapped_smiles or not isinstance(mapped_smiles, str):
            self._template_fail("empty_input")
            return None
        if ">" not in mapped_smiles:
            self._template_fail("not_a_reaction")
            return None

        parts = mapped_smiles.split(">")
        reactants, products = parts[0], parts[-1]   # drops agents in A>B>C
        if not reactants or not products:
            self._template_fail("empty_side")
            return None

        # rdchiral needs atom maps; without them it returns a dict with no
        # 'reaction_smarts' key -- which is TRUTHY. Fail fast instead.
        if ":" not in reactants or ":" not in products:
            self._template_fail("unmapped_input")
            return None

        try:
            result = extract_from_reaction(
                {"_id": 0, "reactants": reactants, "products": products}
            )
        except Exception as e:
            # WARNING, not debug: a systematic break must be visible in the log.
            self._template_fail(f"exception:{type(e).__name__}")
            logger.warning("rdchiral raised %s on %.120s", type(e).__name__, mapped_smiles)
            return None

        if not result or "reaction_smarts" not in result:
            self._template_fail("no_atom_change")
            return None

        retro = result["reaction_smarts"]
        return {
            "template": self._reverse_template(retro),   # forward direction
            "retro_template": retro,                     # as rdchiral emits it
            "radius": radius,
        }


    def _template_fail(self, reason):
        """Count template-extraction failures by reason (add to AtomMapper)."""
        if not hasattr(self, "template_failures"):
            self.template_failures = {}
        self.template_failures[reason] = self.template_failures.get(reason, 0) + 1

    def extract_templates_batch(self, mapped_smiles_list, radius=1, workers=N_WORKERS):
        """Replaces the serial loop. Chunked so worker startup is amortised."""
        if len(mapped_smiles_list) < 500 or workers <= 1:
            return [_extract_one(s, radius) for s in mapped_smiles_list]
        with ProcessPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(_extract_one, mapped_smiles_list, chunksize=200))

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