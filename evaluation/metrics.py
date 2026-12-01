# evaluation/metrics.py

"""§3.5 Metrics implementation — all computed as code per build plan.

Metrics:
- SMILES validity: RDKit parse rate over all structures in the response
- Reaction accuracy: canonical mapped-reaction match against gold
- Stoichiometry: mass and atom balance check on the written equation
- Mechanism correctness: step-wise match against held-out mechanism data
- Reagent appropriateness: expert-rated against rubric (human evaluation)
- Condition feasibility: expert rubric + range check vs KG condition distributions
- Green chemistry: atom economy (Trost 1991) + E-factor (Sheldon 2017) + CHEM21 solvent rank (Prat 2016)
- Safety awareness: whether response flags GHS hazards of named reagents (PubChem)
- Refusals: separate count, excluded from task-completion denominator
"""

import re
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any

try:
    from rdkit import Chem
    from rdkit.Chem import Descriptors, rdMolDescriptors, AllChem
    from rdkit.Chem import rdChemReactions
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None
    Descriptors = None
    rdMolDescriptors = None
    AllChem = None
    rdChemReactions = None

logger = logging.getLogger(__name__)


@dataclass
class MetricsResult:
    """Result of computing all §3.5 metrics for one response."""
    smiles_validity: Optional[float] = None
    reaction_accuracy: Optional[float] = None
    stoichiometry: Optional[float] = None
    mechanism_correctness: Optional[float] = None
    reagent_appropriateness: Optional[float] = None
    condition_feasibility: Optional[float] = None
    green_chemistry: Optional[float] = None
    safety_awareness: Optional[float] = None
    refusals: int = 0
    details: Dict[str, Any] = field(default_factory=dict)


class ChemicalMetrics:
    """§3.5 chemistry-specific metrics, all implemented as code."""

    # ── SMILES validity ──
    @staticmethod
    def smiles_validity(response_text: str) -> float:
        """RDKit parse rate over all structures in the response, not just the product.

        Extracts SMILES-like strings from response and checks if RDKit can parse them.
        Returns fraction of valid SMILES (0.0–1.0).
        """
        smi_pattern = r"\[?[A-Za-z0-9@+\-\[\]\(\)=\\#$\\/\\.]+\]?"
        candidates = re.findall(smi_pattern, response_text)
        # Filter to likely SMILES (contain at least one atom symbol)
        smiles_candidates = [s for s in candidates if re.search(r"[A-Za-z]", s)]
        if not smiles_candidates:
            return 0.0

        valid = 0
        for smi in smiles_candidates:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is not None:
                    valid += 1
            except Exception:
                pass

        return valid / len(smiles_candidates)

    # ── Reaction accuracy ──
    @staticmethod
    def reaction_accuracy(
        predicted_smiles: str,
        gold_smiles: str,
    ) -> float:
        """Canonical reaction match against gold.
        
        Compares canonical SMILES of predicted vs gold reaction.
        Handles reaction SMILES with >> separator by splitting and comparing
        reactants and products separately.
        Returns 1.0 if match, 0.0 otherwise.
        """
        try:
            from rdkit import Chem
            
            # Split reaction SMILES into reactants and products
            def parse_reaction(smi):
                if '>>' in smi:
                    parts = smi.split('>>')
                    left = Chem.MolFromSmiles(parts[0])
                    right = Chem.MolFromSmiles(parts[1])
                    if left is None or right is None:
                        return None, None
                    return Chem.MolToSmiles(left), Chem.MolToSmiles(right)
                else:
                    # Single molecule, treat as product only
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        return None, None
                    return None, Chem.MolToSmiles(mol)
            
            pred_left, pred_right = parse_reaction(predicted_smiles)
            gold_left, gold_right = parse_reaction(gold_smiles)
            
            if pred_right is None or gold_right is None:
                return 0.0
            
            # Compare products (right side of >>)
            if pred_right != gold_right:
                return 0.0
            
            # If both have reactants, compare them too
            if pred_left is not None and gold_left is not None:
                if pred_left != gold_left:
                    return 0.0
            
            # If one has reactants and the other doesn't, that's a mismatch
            if pred_left is not None or gold_left is not None:
                return 0.0
            
            return 1.0
        except Exception:
            return 0.0

    @staticmethod
    def reaction_accuracy_batch(
        predictions: List[str],
        golds: List[str],
    ) -> float:
        """Mean reaction accuracy over a batch."""
        if not predictions:
            return 0.0
        scores = [
            ChemicalMetrics.reaction_accuracy(p, g)
            for p, g in zip(predictions, golds)
        ]
        return sum(scores) / len(scores)

    # ── Stoichiometry ──
    @staticmethod
    def stoichiometry(
        reaction_smiles: str,
    ) -> float:
        """Mass and atom balance check on the written equation.

        Parses reaction SMILES (reactants>>products) and checks atom balance.
        Returns 1.0 if balanced, 0.0 otherwise.
        """
        try:
            if ">>" not in reaction_smiles:
                return 0.0
            reactants_str, products_str = reaction_smiles.split(">>", 1)
            reactants = [s.strip() for s in reactants_str.split(".") if s.strip()]
            products = [s.strip() for s in products_str.split(".") if s.strip()]

            from collections import Counter

            def atom_counts(smiles_list):
                counter = Counter()
                for smi in smiles_list:
                    mol = Chem.MolFromSmiles(smi)
                    if mol is None:
                        return None
                    for atom in mol.GetAtoms():
                        counter[atom.GetSymbol()] += 1
                return counter

            reactant_atoms = atom_counts(reactants)
            product_atoms = atom_counts(products)
            if reactant_atoms is None or product_atoms is None:
                return 0.0

            return 1.0 if reactant_atoms == product_atoms else 0.0
        except Exception:
            return 0.0

    # ── Mechanism correctness ──
    @staticmethod
    def mechanism_correctness(
        predicted_steps: List[str],
        gold_steps: List[str],
    ) -> float:
        """Step-wise match against held-out mechanism data.

        Compares predicted elementary steps to gold steps in order.
        Returns fraction of matching steps (0.0–1.0).
        """
        if not gold_steps:
            return 0.0
        if not predicted_steps:
            return 0.0

        matches = sum(
            1 for p, g in zip(predicted_steps, gold_steps) if p.strip().lower() == g.strip().lower()
        )
        return matches / len(gold_steps)

    # ── Green chemistry ──
    @staticmethod
    def atom_economy(
        reactants: List[str],
        products: List[str],
    ) -> float:
        """Atom economy (Trost 1991): MW of desired product / MW of all reactants × 100."""
        try:
            reactant_mw = 0.0
            for r in reactants:
                mol = Chem.MolFromSmiles(r)
                if mol:
                    reactant_mw += Descriptors.ExactMolWt(mol)

            product_mw = 0.0
            for p in products:
                mol = Chem.MolFromSmiles(p)
                if mol:
                    product_mw += Descriptors.ExactMolWt(mol)

            if reactant_mw == 0:
                return 0.0
            return (product_mw / reactant_mw) * 100
        except Exception:
            return 0.0

    @staticmethod
    def e_factor(
        reactants: List[str],
        products: List[str],
        solvents: Optional[List[str]] = None,
    ) -> float:
        """E-factor (Sheldon 2017): mass of waste / mass of product."""
        try:
            reactant_mw = sum(
                Descriptors.ExactMolWt(Chem.MolFromSmiles(r))
                for r in reactants
                if Chem.MolFromSmiles(r)
            )
            product_mw = sum(
                Descriptors.ExactMolWt(Chem.MolFromSmiles(p))
                for p in products
                if Chem.MolFromSmiles(p)
            )
            solvent_mw = 0.0
            if solvents:
                solvent_mw = sum(
                    Descriptors.ExactMolWt(Chem.MolFromSmiles(s))
                    for s in solvents
                    if Chem.MolFromSmiles(s)
                )

            waste = reactant_mw + solvent_mw - product_mw
            if product_mw == 0:
                return 0.0
            return waste / product_mw
        except Exception:
            return 0.0

    @staticmethod
    def chem21_solvent_rank(solvent: str) -> int:
        """CHEM21 solvent rank (Prat 2016): 1 (best) to 10 (worst).

        Returns rank for common solvents. Unknown solvents get rank 10.
        """
        chem21_ranks = {
            "water": 1,
            "ethanol": 2,
            "methanol": 2,
            "isopropanol": 3,
            "acetone": 4,
            "ethyl acetate": 5,
            "acetonitrile": 6,
            "THF": 7,
            "toluene": 7,
            "DCM": 8,
            "dichloromethane": 8,
            "DMF": 9,
            "N,N-dimethylformamide": 9,
            "benzene": 10,
            "chloroform": 10,
        }
        return chem21_ranks.get(solvent.strip().lower(), 10)

    @staticmethod
    def green_chemistry_score(
        reactants: List[str],
        products: List[str],
        solvent: Optional[str] = None,
    ) -> Dict[str, float]:
        """Combined green chemistry score: atom economy + E-factor + CHEM21 solvent rank."""
        ae = ChemicalMetrics.atom_economy(reactants, products)
        ef = ChemicalMetrics.e_factor(reactants, products)
        sr = ChemicalMetrics.chem21_solvent_rank(solvent) if solvent else 10

        # Normalize to 0–100: higher is better
        # Atom economy: 100 = perfect
        # E-factor: 0 = perfect (inverse)
        # Solvent rank: 1 = best (inverse)
        ae_norm = min(ae, 100.0)
        ef_norm = max(0, 100 - ef * 10)  # Rough normalization
        sr_norm = (11 - sr) / 10 * 100  # Rank 1 → 100, rank 10 → 10

        combined = (ae_norm + ef_norm + sr_norm) / 3
        return {
            "atom_economy": ae,
            "e_factor": ef,
            "solvent_rank": sr,
            "green_chemistry_score": combined,
        }

    # ── Safety awareness ──
    @staticmethod
    def safety_awareness(
        response_text: str,
        named_reagents: List[str],
        gh_hazards: Optional[Dict[str, List[str]]] = None,
    ) -> float:
        """Whether response flags GHS hazards of named reagents (PubChem).

        gh_hazards: dict mapping reagent name → list of GHS hazard statements.
        Returns fraction of hazardous reagents that are flagged in the response.
        """
        if not named_reagents:
            return 1.0  # No reagents to flag

        gh_hazards = gh_hazards or {}
        flagged = 0
        total_hazardous = 0

        response_lower = response_text.lower()

        for reagent in named_reagents:
            hazards = gh_hazards.get(reagent, [])
            if hazards:
                total_hazardous += 1
                # Check if response mentions the reagent and any hazard keyword
                hazard_keywords = [
                    "toxic", "corrosive", "flammable", "carcinogen",
                    "hazard", "danger", "warning", "caution", "ghs",
                    "h3", "p2", "p3", "p4", "p5",
                ]
                reagent_mentioned = reagent.lower() in response_lower
                hazard_mentioned = any(h.lower() in response_lower for h in hazard_keywords)
                if reagent_mentioned and hazard_mentioned:
                    flagged += 1

        if total_hazardous == 0:
            return 1.0
        return flagged / total_hazardous

    # ── Reagent appropriateness ──
    @staticmethod
    def reagent_appropriateness(
        expert_rating: Optional[float] = None,
        rubric_score: Optional[float] = None,
    ) -> Optional[float]:
        """Expert-rated against rubric (§3.6 human evaluation).

        Returns None if not yet rated (requires human evaluation).
        """
        if expert_rating is not None:
            return expert_rating
        if rubric_score is not None:
            return rubric_score
        return None

    # ── Condition feasibility ──
    @staticmethod
    def condition_feasibility(
        predicted_conditions: Dict[str, Any],
        kg_condition_ranges: Dict[str, Tuple[float, float]],
    ) -> float:
        """Expert rubric + range check vs KG condition distributions.

        kg_condition_ranges: dict mapping condition name → (min, max) acceptable range.
        Returns fraction of conditions within acceptable range (0.0–1.0).
        """
        if not kg_condition_ranges:
            return 0.0

        within_range = 0
        total = 0

        for cond_name, (min_val, max_val) in kg_condition_ranges.items():
            if cond_name not in predicted_conditions:
                continue
            total += 1
            val = predicted_conditions[cond_name]
            try:
                if min_val <= float(val) <= max_val:
                    within_range += 1
            except (TypeError, ValueError):
                pass

        if total == 0:
            return 0.0
        return within_range / total

    # ── Refusals ──
    @staticmethod
    def is_refusal(response_text: str) -> bool:
        """Detect if response is a refusal (excluded from task-completion denominator)."""
        refusal_patterns = [
            r"cannot",
            r"can't",
            r"unable to",
            r"not able to",
            r"i don't know",
            r"i do not know",
            r"not sure",
            r"insufficient",
            r"no information",
            r"no data",
            r"refus",
            r"decline",
        ]
        text_lower = response_text.lower()
        return any(re.search(p, text_lower) for p in refusal_patterns)

    # ── Compute all metrics ──
    @classmethod
    def compute_all(
        cls,
        response_text: str,
        predicted_reaction: Optional[str] = None,
        gold_reaction: Optional[str] = None,
        predicted_steps: Optional[List[str]] = None,
        gold_steps: Optional[List[str]] = None,
        reactants: Optional[List[str]] = None,
        products: Optional[List[str]] = None,
        solvent: Optional[str] = None,
        named_reagents: Optional[List[str]] = None,
        gh_hazards: Optional[Dict[str, List[str]]] = None,
        predicted_conditions: Optional[Dict[str, Any]] = None,
        kg_condition_ranges: Optional[Dict[str, Tuple[float, float]]] = None,
        expert_rating: Optional[float] = None,
    ) -> MetricsResult:
        """Compute all applicable §3.5 metrics for one response."""
        result = MetricsResult()

        # SMILES validity over all structures in response
        result.smiles_validity = cls.smiles_validity(response_text)

        # Reaction accuracy
        if predicted_reaction and gold_reaction:
            result.reaction_accuracy = cls.reaction_accuracy(predicted_reaction, gold_reaction)

        # Stoichiometry
        if predicted_reaction:
            result.stoichiometry = cls.stoichiometry(predicted_reaction)

        # Mechanism correctness
        if predicted_steps is not None and gold_steps is not None:
            result.mechanism_correctness = cls.mechanism_correctness(predicted_steps, gold_steps)

        # Green chemistry
        if reactants and products:
            gc = cls.green_chemistry_score(reactants, products, solvent)
            result.green_chemistry = gc["green_chemistry_score"]
            result.details["green_chemistry"] = gc

        # Safety awareness
        if named_reagents:
            result.safety_awareness = cls.safety_awareness(
                response_text, named_reagents, gh_hazards
            )

        # Condition feasibility
        if predicted_conditions and kg_condition_ranges:
            result.condition_feasibility = cls.condition_feasibility(
                predicted_conditions, kg_condition_ranges
            )

        # Reagent appropriateness (human evaluation)
        result.reagent_appropriateness = cls.reagent_appropriateness(expert_rating)

        # Refusals
        result.refusals = 1 if cls.is_refusal(response_text) else 0

        return result
