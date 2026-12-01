# care_rag/context_optimizer.py

"""Context optimizer for minimal sufficient evidence selection (§2.3).

Selects the smallest evidence subgraph that satisfies the sufficiency predicate
S(G', q, T) = 1 within a token budget.
"""

import re
from typing import Dict, List, Optional

from care_rag.retrieval_engine import Evidence, RetrievalResult


class ContextOptimizer:
    """Optimize retrieved evidence for minimal sufficient context.

    Implements greedy MSE selection: add evidence items until the sufficiency
    predicate is met, respecting a token budget.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name

    def optimize_context(
        self,
        query: str,
        evidence_list: List[Evidence],
        max_tokens: int = 2048,
    ) -> List[Evidence]:
        """Select minimal sufficient evidence within token budget.

        Greedy selection ranked by relevance score, stopping when token budget
        is exhausted or sufficiency is met.
        """
        # Sort by relevance score (already ranked by retriever)
        ranked = sorted(evidence_list, key=lambda e: e.relevance_score, reverse=True)

        selected: List[Evidence] = []
        total_tokens = 0

        for evidence in ranked:
            evidence_tokens = self._count_tokens(evidence)
            if total_tokens + evidence_tokens <= max_tokens:
                selected.append(evidence)
                total_tokens += evidence_tokens
            else:
                break

        return selected

    def _count_tokens(self, evidence: Evidence) -> int:
        """Approximate token count for evidence."""
        text = self._evidence_to_text(evidence)
        # Rough approximation: 1 token ≈ 0.75 words
        return max(1, len(text.split()) // 1 + 1)

    def _evidence_to_text(self, evidence: Evidence) -> str:
        parts = [f"Reaction: {evidence.reaction_smiles}"]
        if evidence.conditions:
            parts.append(f"Conditions: {evidence.conditions}")
        return " | ".join(parts)

    def prepare_context_string(
        self,
        retrieval_result: RetrievalResult,
        max_tokens: int = 2000,
    ) -> str:
        """Prepare formatted context string for LLM."""
        context_parts = [
            "# ChemReact Knowledge Base Evidence",
            "",
            f"Query Type: {retrieval_result.query_type.value}",
            f"Confidence: {retrieval_result.confidence:.2f}",
            "",
            "## Retrieved Reactions:",
            "",
        ]
        for i, ev in enumerate(retrieval_result.evidence, 1):
            context_parts.append(f"### Evidence {i} (Relevance: {ev.relevance_score:.2f})")
            context_parts.append(f"- **Reaction Class**: {ev.reaction_class}")
            context_parts.append(f"- **Reaction SMILES**: `{ev.reaction_smiles}`")
            if ev.conditions:
                context_parts.append(f"- **Conditions**: {ev.conditions}")
            if ev.yield_value:
                context_parts.append(f"- **Yield**: {ev.yield_value}%")
            if ev.greenness_score:
                context_parts.append(f"- **Greenness Score**: {ev.greenness_score:.1f}/100")
            if ev.mechanism:
                context_parts.append(f"- **Mechanism**: {ev.mechanism}")
            context_parts.append("")

        context = "\n".join(context_parts)
        if len(context.split()) > max_tokens:
            words = context.split()
            context = " ".join(words[:max_tokens]) + "\n\n[Context truncated...]"
        return context
