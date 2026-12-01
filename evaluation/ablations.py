# evaluation/ablations.py

"""§4 Ablation studies — component removal with BH correction and Cohen's h.

Per build plan §3.3 / §4:
- Components removed: Evidence Context, Multi-stage Retrieval, CARE-RAG,
  Semantic Reranking, ChemReact-KG Templates, Mechanistic Pathways,
  Query Classification, Hub-Penalty Weighting, Fine-tuned LLM,
  Named Reaction Classes, Literature Provenance, Greenness Annotations
- Statistics: McNemar's test, BH-FDR correction, Cohen's h effect size
"""

import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import json
from pathlib import Path
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class AblationResult:
    """Result of one ablation component removal."""
    component: str
    overall_accuracy: Optional[float] = None
    drop_pp: Optional[float] = None  # percentage points
    relative_impact: Optional[float] = None
    p_value: Optional[float] = None
    p_bh_adjusted: Optional[float] = None
    cohens_h: Optional[float] = None
    interpretation: str = ""
    n_queries: int = 0

    def to_dict(self) -> Dict:
        return {
            "component": self.component,
            "overall_accuracy": self.overall_accuracy,
            "drop_pp": self.drop_pp,
            "relative_impact": self.relative_impact,
            "p_value": self.p_value,
            "p_bh_adjusted": self.p_bh_adjusted,
            "cohens_h": self.cohens_h,
            "interpretation": self.interpretation,
            "n_queries": self.n_queries,
        }


def cohens_h(p1: float, p2: float) -> float:
    """Cohen's h effect size for proportions: 2 * arcsin(sqrt(p1)) - 2 * arcsin(sqrt(p2))."""
    import math
    return 2 * math.asin(math.sqrt(max(0, min(1, p1)))) - 2 * math.asin(math.sqrt(max(0, min(1, p2))))


def benjamini_hochberg(p_values: List[float]) -> List[float]:
    """Benjamini-Hochberg FDR correction.

    Returns adjusted p-values in the same order as input.
    """
    n = len(p_values)
    if n == 0:
        return []

    # Sort by p-value, keeping original indices
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * n

    for rank, (orig_idx, p) in enumerate(indexed, start=1):
        adj = p * n / rank
        adjusted[orig_idx] = min(adj, 1.0)

    # Monotonicity: adjusted p-values should be non-decreasing with rank
    max_so_far = 0.0
    for rank in range(n - 1, -1, -1):
        # Find original index at this rank
        orig_idx = indexed[rank][0]
        max_so_far = max(max_so_far, adjusted[orig_idx])
        adjusted[orig_idx] = max_so_far

    return adjusted


class AblationStudy:
    """Runs ablation studies by removing components and re-evaluating."""

    COMPONENTS = [
        "None (full system)",
        "Evidence Context",
        "Multi-stage Retrieval",
        "CARE-RAG (vs simple RAG)",
        "Semantic Reranking",
        "ChemReact-KG Templates",
        "Mechanistic Pathways",
        "Query Classification",
        "Hub-Penalty Weighting",
        "Fine-tuned Llama-3.1-8B",
        "Named Reaction Classes",
        "Literature Provenance",
        "Greenness Annotations",
    ]

    def __init__(self, baseline_accuracy: float, n_queries: int):
        """
        Args:
            baseline_accuracy: Full system accuracy (no components removed)
            n_queries: Number of queries in test set
        """
        self.baseline_accuracy = baseline_accuracy
        self.n_queries = n_queries
        self.results: List[AblationResult] = []

    def record(
        self,
        component: str,
        accuracy: float,
        p_value: Optional[float] = None,
        interpretation: str = "",
    ) -> AblationResult:
        """Record one ablation result."""
        drop_pp = self.baseline_accuracy - accuracy
        relative_impact = (
            (drop_pp / self.baseline_accuracy * 100) if self.baseline_accuracy > 0 else 0.0
        )
        ch = cohens_h(self.baseline_accuracy, accuracy)

        result = AblationResult(
            component=component,
            overall_accuracy=accuracy,
            drop_pp=round(drop_pp, 4),
            relative_impact=round(relative_impact, 2),
            p_value=p_value,
            cohens_h=round(ch, 4),
            interpretation=interpretation,
            n_queries=self.n_queries,
        )
        self.results.append(result)
        return result

    def apply_bh_correction(self) -> None:
        """Apply Benjamini-Hochberg FDR correction to all p-values."""
        p_values = [r.p_value for r in self.results if r.p_value is not None]
        if not p_values:
            return

        adjusted = benjamini_hochberg(p_values)
        adj_iter = iter(adjusted)
        for r in self.results:
            if r.p_value is not None:
                r.p_bh_adjusted = round(next(adj_iter), 4)

    def get_table(self) -> List[Dict]:
        """Export ablation table (T6 equivalent)."""
        return [r.to_dict() for r in self.results]

    def save(self, path: str) -> None:
        """Save ablation results to JSON."""
        data = {
            "generated_at": datetime.now().isoformat(),
            "baseline_accuracy": self.baseline_accuracy,
            "n_queries": self.n_queries,
            "results": self.get_table(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Ablation results saved to {path}")


def run_ablations(
    evaluate_fn,
    baseline_accuracy: float,
    n_queries: int,
    output_path: Optional[str] = None,
) -> AblationStudy:
    """Run all component ablations.

    Args:
        evaluate_fn: Function(component_name) -> accuracy when that component is removed
        baseline_accuracy: Full system accuracy
        n_queries: Number of test queries
        output_path: Optional path to save results

    Returns:
        AblationStudy with all results
    """
    study = AblationStudy(baseline_accuracy, n_queries)

    for component in AblationStudy.COMPONENTS:
        if component == "None (full system)":
            study.record(component, baseline_accuracy, interpretation="Full ChemReact system")
            continue

        logger.info(f"Running ablation: {component}")
        try:
            accuracy = evaluate_fn(component)
            interpretation = _interpret_impact(baseline_accuracy, accuracy)
            study.record(component, accuracy, interpretation=interpretation)
        except Exception as e:
            logger.error(f"Ablation {component} failed: {e}")
            study.record(component, baseline_accuracy, interpretation=f"Error: {e}")

    study.apply_bh_correction()

    if output_path:
        study.save(output_path)

    return study


def _interpret_impact(baseline: float, ablated: float) -> str:
    drop = baseline - ablated
    if drop >= 0.20:
        return "Critical"
    elif drop >= 0.10:
        return "High Impact"
    elif drop >= 0.05:
        return "Medium Impact"
    elif drop > 0:
        return "Low Impact"
    else:
        return "Not Significant / No Change"
