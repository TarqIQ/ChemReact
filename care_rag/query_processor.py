# care_rag/query_processor.py

"""Chemical query parsing and classification for CARE-RAG (§2.3).

Classifies each query into a retrieval task type and extracts chemical entities.
This is the first stage of the dual-classification pipeline:
    T = f_theta(q)   (query classification)
"""

from enum import Enum
import re
from typing import Dict, List, Optional

try:
    from rdkit import Chem
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None


class QueryType(Enum):
    """Types of chemistry queries — determines retrieval priority (§2.3)."""
    FORWARD_PREDICTION = "forward_prediction"
    RETROSYNTHESIS = "retrosynthesis"
    CONDITION_OPTIMIZATION = "condition_optimization"
    MECHANISM = "mechanism"
    REAGENT_SELECTION = "reagent_selection"
    GREEN_CHEMISTRY = "green_chemistry"
    SAFETY = "safety"
    GENERAL = "general"


class ChemicalQueryProcessor:
    """Process and classify chemical queries.

    Maps each query q to a retrieval task T via pattern matching.
    Extracts chemical entities (SMILES, IUPAC names, reaction classes, conditions).
    """

    def __init__(self):
        self.patterns = {
            QueryType.FORWARD_PREDICTION: [
                r"what is the product",
                r"predict the outcome",
                r"what happens when",
                r"reaction of",
                r"what forms when",
                r"forward prediction",
            ],
            QueryType.RETROSYNTHESIS: [
                r"how to make",
                r"synthesize",
                r"prepare",
                r"synthesis of",
                r"retrosynthesis",
                r"synthetic route",
                r"disconnect",
            ],
            QueryType.CONDITION_OPTIMIZATION: [
                r"optimize",
                r"improve",
                r"better conditions",
                r"best conditions",
                r"increase yield",
                r"higher yield",
                r"optimal conditions",
            ],
            QueryType.MECHANISM: [
                r"mechanism",
                r"how does",
                r"pathway",
                r"steps",
                r"intermediate",
                r"transition state",
                r"arrow.pushing",
            ],
            QueryType.REAGENT_SELECTION: [
                r"which reagent",
                r"what catalyst",
                r"choose",
                r"select",
                r"alternative reagent",
                r"reagent selection",
            ],
            QueryType.GREEN_CHEMISTRY: [
                r"green",
                r"sustainable",
                r"environmentally friendly",
                r"eco.friendly",
                r"greener alternative",
                r"atom economy",
                r"e.factor",
            ],
            QueryType.SAFETY: [
                r"safety",
                r"hazard",
                r"toxic",
                r"dangerous",
                r"ghs",
                r"ghs.classif",
                r"unsafe",
            ],
        }

    def process(self, query: str) -> Dict:
        """Process and classify a chemistry query.

        Returns:
            Dict with original_query, query_type, entities, embedding-ready text.
        """
        query_type = self._classify_query(query)
        entities = self._extract_entities(query)

        return {
            "original_query": query,
            "query_type": query_type,
            "entities": entities,
            "processed_query": query,
        }

    def _classify_query(self, query: str) -> QueryType:
        """Classify query type based on keyword patterns."""
        query_lower = query.lower()
        scores: Dict[QueryType, int] = {}

        for qtype, patterns in self.patterns.items():
            score = sum(1 for p in patterns if re.search(p, query_lower))
            scores[qtype] = score

        if max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return QueryType.GENERAL

    def _extract_entities(self, query: str) -> Dict:
        """Extract chemical entities from query.

        Uses RDKit to validate SMILES tokens and simple regex for reaction classes.
        """
        entities: Dict = {
            "molecules": [],
            "reaction_types": [],
            "conditions": [],
        }

        # Extract potential SMILES tokens and validate with RDKit
        token_pattern = r"[A-Z][A-Za-z0-9@+\-\[\]\(\)=#$\\\\/\\\\.]"
        potential_smiles = re.findall(token_pattern, query)
        for token in potential_smiles:
            if RDKIT_AVAILABLE and Chem is not None:
                mol = Chem.MolFromSmiles(token)
                if mol is not None:
                    entities["molecules"].append(
                        {"smiles": Chem.MolToSmiles(mol), "source": "smiles"}
                    )

        # Extract reaction class names
        reaction_types = [
            "heck", "suzuki", "grignard", "aldol", "diels-alder",
            "esterification", "amide formation", "nitration", "sulfonation",
            "hydrogenation", "oxidation", "reduction",
        ]
        query_lower = query.lower()
        for rxn_type in reaction_types:
            if rxn_type in query_lower:
                entities["reaction_types"].append(rxn_type)

        return entities
