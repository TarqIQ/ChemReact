# care_rag/retrieval_engine.py

"""CARE-RAG retrieval engine over ChemReact-KG (§2.3).

Implements:
- Multi-stage retrieval: coarse → context filter → rerank → top-k
- Minimal Sufficient Evidence (MSE) subgraph selection
- Hub-penalty weighting: w_v' = w_v / (1 + lambda * d_v)
- Dual classification: query type T + evidence relevance y_v in {essential, supportive, irrelevant}
"""

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from neo4j import GraphDatabase
from transformers import AutoModel, AutoTokenizer

from care_rag.query_processor import QueryType

logger = logging.getLogger(__name__)


class EvidenceRelevance(Enum):
    """Evidence classifier output: y_v = g_phi(v | q, T) (§2.3)."""
    ESSENTIAL = "essential"
    SUPPORTIVE = "supportive"
    IRRELEVANT = "irrelevant"


@dataclass
class Evidence:
    """Evidence retrieved from ChemReact-KG."""
    reaction_id: str
    reaction_smiles: str
    reaction_class: str
    conditions: Dict = field(default_factory=dict)
    yield_value: Optional[float] = None
    greenness_score: Optional[float] = None
    mechanism: Optional[str] = None
    relevance_score: float = 0.0
    relevance_class: EvidenceRelevance = EvidenceRelevance.SUPPORTIVE
    source: str = "ChemReact-KG"
    node_degree: int = 0  # For hub-penalty weighting


@dataclass
class RetrievalResult:
    """Result from CARE-RAG retrieval."""
    query: str
    query_type: QueryType
    evidence: List[Evidence]
    context_summary: str
    confidence: float
    mse_subgraph_size: int = 0


class ContextAwareRetriever:
    """Context-Aware Retrieval Engine — core of CARE-RAG (§2.3).

    Retrieves evidence subgraphs from Neo4j ChemReact-KG using:
    1. Query classification-directed coarse retrieval
    2. Context-aware filtering (essential/supportive/irrelevant)
    3. Minimal Sufficient Evidence (MSE) subgraph selection
    4. Hub-penalty weighting to suppress overrepresented nodes
    """

    def __init__(
        self,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
        hub_penalty_lambda: float = 0.1,
    ):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.embed_model = AutoModel.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")
        self.embed_model.eval()
        self.hub_penalty_lambda = hub_penalty_lambda
        logger.info(f"ContextAwareRetriever initialized (hub_penalty_lambda={hub_penalty_lambda})")

    def close(self):
        self.driver.close()

    def _encode(self, text: str) -> np.ndarray:
        """Encode text to embedding vector."""
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512, padding=True)
        with torch.no_grad():
            outputs = self.embed_model(**inputs)
            # Mean pooling
            embeddings = outputs.last_hidden_state.mean(dim=1)
            return embeddings.cpu().numpy().flatten()

    def retrieve(
        self,
        processed_query: Dict,
        k: int = 5,
    ) -> RetrievalResult:
        """Multi-stage retrieval process (§2.3)."""
        query_type = processed_query["query_type"]
        query_text = processed_query["original_query"]

        # Stage 1: Coarse retrieval (3x candidates for reranking)
        candidates = self._coarse_retrieval(processed_query, k * 3)
        logger.info(f"Stage 1: {len(candidates)} coarse candidates")

        # Stage 2: Context-aware filtering
        filtered = self._context_filter(candidates, processed_query)
        logger.info(f"Stage 2: {len(filtered)} after context filter")

        # Stage 3: Hub-penalty weighting + semantic reranking
        reranked = self._rerank(candidates, processed_query)
        logger.info(f"Stage 3: {len(reranked)} after reranking")

        # Stage 4: Hub-penalty weighting + semantic reranking
        mse_evidence = self._select_mse_subgraph(reranked, query_type, k)
        logger.info(f"Stage 4: {len(mse_evidence)} in MSE subgraph")

        # Stage 5: Top-k selection
        top_k = mse_evidence[:k]

        context_summary = self._generate_context_summary(top_k)
        confidence = self._compute_confidence(top_k)

        return RetrievalResult(
            query=query_text,
            query_type=query_type,
            evidence=top_k,
            context_summary=context_summary,
            confidence=confidence,
            mse_subgraph_size=len(mse_evidence),
        )

    def _coarse_retrieval(
        self,
        processed_query: Dict,
        k: int,
    ) -> List[Evidence]:
        """Stage 1: Coarse retrieval based on query type (§2.3)."""
        query_type = processed_query["query_type"]
        entities = processed_query.get("entities", {})

        with self.driver.session() as session:
            if query_type == QueryType.FORWARD_PREDICTION:
                return self._retrieve_forward_precedents(session, entities, k)
            elif query_type == QueryType.RETROSYNTHESIS:
                return self._retrieve_retro_precedents(session, entities, k)
            elif query_type == QueryType.CONDITION_OPTIMIZATION:
                return self._retrieve_condition_variations(session, entities, k)
            elif query_type == QueryType.MECHANISM:
                return self._retrieve_mechanisms(session, entities, k)
            elif query_type == QueryType.GREEN_CHEMISTRY:
                return self._retrieve_green_reactions(session, k)
            elif query_type == QueryType.SAFETY:
                return self._retrieve_safety_reactions(session, k)
            else:
                return self._retrieve_similar_reactions(session, processed_query, k)

    def _retrieve_forward_precedents(
        self, session, entities: Dict, k: int
    ) -> List[Evidence]:
        reaction_types = entities.get("reaction_types", [])
        if reaction_types:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.reaction_class IN $reaction_types
                OPTIONAL MATCH (m:Molecule)-[:REACTANT_IN]->(r)
                OPTIONAL MATCH (p:Molecule)-[:PRODUCT_OF]->(r)
                RETURN r,
                       collect(DISTINCT m.smiles) AS reactants,
                       collect(DISTINCT p.smiles) AS products
                ORDER BY r.yield DESC
                LIMIT $k
            """, reaction_types=reaction_types, k=k)
        else:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.yield IS NOT NULL
                RETURN r
                ORDER BY r.yield DESC
                LIMIT $k
            """, k=k)
        return self._parse_evidence(result)

    def _retrieve_retro_precedents(
        self, session, entities: Dict, k: int
    ) -> List[Evidence]:
        reaction_types = entities.get("reaction_types", [])
        if reaction_types:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.reaction_class IN $reaction_types
                OPTIONAL MATCH (t:Template)<-[:MATCHES_TEMPLATE]-(r)
                RETURN r, t
                ORDER BY r.yield DESC
                LIMIT $k
            """, reaction_types=reaction_types, k=k)
        else:
            result = session.run("""
                MATCH (r:Reaction)
                OPTIONAL MATCH (t:Template)<-[:MATCHES_TEMPLATE]-(r)
                RETURN r, t
                ORDER BY r.yield DESC
                LIMIT $k
            """, k=k)
        return self._parse_evidence(result)

    def _retrieve_condition_variations(
        self, session, entities: Dict, k: int
    ) -> List[Evidence]:
        reaction_types = entities.get("reaction_types", [])
        if reaction_types:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.reaction_class IN $reaction_types
                  AND r.yield > 60
                  AND r.greenness_score IS NOT NULL
                RETURN r
                ORDER BY r.greenness_score DESC, r.yield DESC
                LIMIT $k
            """, reaction_types=reaction_types, k=k)
        else:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.yield > 60
                  AND r.greenness_score IS NOT NULL
                RETURN r
                ORDER BY r.greenness_score DESC
                LIMIT $k
            """, k=k)
        return self._parse_evidence(result)

    def _retrieve_mechanisms(
        self, session, entities: Dict, k: int
    ) -> List[Evidence]:
        reaction_types = entities.get("reaction_types", [])
        if reaction_types:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.reaction_class IN $reaction_types
                  AND r.mechanism IS NOT NULL
                RETURN r
                LIMIT $k
            """, reaction_types=reaction_types, k=k)
        else:
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.mechanism IS NOT NULL
                RETURN r
                LIMIT $k
            """, k=k)
        return self._parse_evidence(result)

    def _retrieve_green_reactions(self, session, k: int) -> List[Evidence]:
        result = session.run("""
            MATCH (r:Reaction)
            WHERE r.greenness_score > 70
            RETURN r
            ORDER BY r.greenness_score DESC
            LIMIT $k
        """, k=k)
        return self._parse_evidence(result)

    def _retrieve_safety_reactions(self, session, k: int) -> List[Evidence]:
        result = session.run("""
            MATCH (r:Reaction)
            WHERE r.safety_flags IS NOT NULL
            RETURN r
            LIMIT $k
        """, k=k)
        return self._parse_evidence(result)

    def _retrieve_similar_reactions(
        self, session, processed_query: Dict, k: int
    ) -> List[Evidence]:
        result = session.run("""
            MATCH (r:Reaction)
            RETURN r
            ORDER BY r.yield DESC
            LIMIT $k
        """, k=k)
        return self._parse_evidence(result)

    def _parse_evidence(self, result) -> List[Evidence]:
        """Parse Neo4j result into Evidence objects with node degree for hub penalty."""
        evidence_list = []
        for record in result:
            r = record.get("r")
            if r is None:
                continue

            conditions = {}
            if "conditions" in r and r["conditions"]:
                conditions = r["conditions"] if isinstance(r["conditions"], dict) else {}
            else:
                for field in ["solvent", "temperature", "catalyst", "time"]:
                    if field in r and r[field] is not None:
                        conditions[field] = r[field]

            node_degree = r.get("degree", 0) or 0

            evidence = Evidence(
                reaction_id=r.get("reaction_id", "unknown"),
                reaction_smiles=r.get("reaction_smiles", ""),
                reaction_class=r.get("reaction_class", "unknown"),
                conditions=conditions,
                yield_value=r.get("yield"),
                greenness_score=r.get("greenness_score"),
                mechanism=r.get("mechanism"),
                relevance_score=0.0,
                relevance_class=EvidenceRelevance.SUPPORTIVE,
                source="ChemReact-KG",
                node_degree=node_degree,
            )
            evidence_list.append(evidence)
        return evidence_list

    def _context_filter(
        self,
        candidates: List[Evidence],
        processed_query: Dict,
    ) -> List[Evidence]:
        """Stage 2: Context-aware filtering (§2.3)."""
        query_type = processed_query["query_type"]
        filtered = []

        for evidence in candidates:
            relevance = EvidenceRelevance.SUPPORTIVE

            if query_type == QueryType.GREEN_CHEMISTRY:
                if evidence.greenness_score is not None and evidence.greenness_score > 60:
                    relevance = EvidenceRelevance.ESSENTIAL
                else:
                    relevance = EvidenceRelevance.IRRELEVANT
            elif query_type == QueryType.CONDITION_OPTIMIZATION:
                if evidence.yield_value is not None and evidence.yield_value > 50:
                    relevance = EvidenceRelevance.ESSENTIAL
                else:
                    relevance = EvidenceRelevance.SUPPORTIVE
            elif query_type == QueryType.SAFETY:
                if evidence.reaction_id != "unknown":
                    relevance = EvidenceRelevance.ESSENTIAL
            else:
                relevance = EvidenceRelevance.ESSENTIAL

            evidence.relevance_class = relevance

            if relevance != EvidenceRelevance.IRRELEVANT:
                filtered.append(evidence)

        return filtered if filtered else candidates

    def _rerank(
        self,
        candidates: List[Evidence],
        processed_query: Dict,
    ) -> List[Evidence]:
        """Stage 3: Hub-penalty weighting + semantic reranking (§2.3)."""
        query_text = processed_query["original_query"]
        query_embedding = self._encode(query_text)

        for evidence in candidates:
            evidence_text = self._evidence_to_text(evidence)
            evidence_embedding = self._encode(evidence_text)

            similarity = float(
                np.dot(query_embedding, evidence_embedding)
                / (np.linalg.norm(query_embedding) * np.linalg.norm(evidence_embedding))
            )

            hub_penalty = 1.0 / (1.0 + self.hub_penalty_lambda * evidence.node_degree)

            metadata_score = self._compute_metadata_score(evidence, processed_query)

            evidence.relevance_score = 0.6 * similarity * hub_penalty + 0.4 * metadata_score

        candidates.sort(key=lambda x: x.relevance_score, reverse=True)
        return candidates

    def _select_mse_subgraph(
        self,
        candidates: List[Evidence],
        query_type: QueryType,
        k: int,
    ) -> List[Evidence]:
        """Stage 4: Minimal Sufficient Evidence (MSE) subgraph selection (§2.3)."""
        selected = []
        seen_classes = set()

        for evidence in candidates:
            is_sufficient = False

            if query_type == QueryType.MECHANISM:
                if evidence.mechanism is not None:
                    is_sufficient = True
            elif query_type == QueryType.CONDITION_OPTIMIZATION:
                if evidence.conditions and evidence.yield_value is not None:
                    is_sufficient = True
            elif query_type == QueryType.GREEN_CHEMISTRY:
                if evidence.greenness_score is not None:
                    is_sufficient = True
            else:
                if evidence.reaction_smiles:
                    is_sufficient = True

            if is_sufficient and evidence.reaction_class not in seen_classes:
                selected.append(evidence)
                seen_classes.add(evidence.reaction_class)

                if len(selected) >= max(k, 3):
                    break

        if not selected:
            selected = candidates[:k]

        return selected

    def _evidence_to_text(self, evidence: Evidence) -> str:
        parts = [f"Reaction class: {evidence.reaction_class}"]
        parts.append(f"Reaction: {evidence.reaction_smiles}")
        if evidence.conditions:
            parts.append(f"Conditions: {evidence.conditions}")
        if evidence.yield_value:
            parts.append(f"Yield: {evidence.yield_value}%")
        if evidence.mechanism:
            parts.append(f"Mechanism: {evidence.mechanism}")
        return " | ".join(parts)

    def _compute_metadata_score(
        self, evidence: Evidence, processed_query: Dict
    ) -> float:
        score = 0.5
        if evidence.yield_value:
            score += min(evidence.yield_value / 200, 0.3)
        if evidence.greenness_score:
            score += min(evidence.greenness_score / 200, 0.2)

        query_type = processed_query["query_type"]
        if query_type == QueryType.GREEN_CHEMISTRY and evidence.greenness_score:
            score += 0.2
        return min(score, 1.0)

    def _generate_context_summary(self, evidence: List[Evidence]) -> str:
        if not evidence:
            return "No relevant evidence found."
        parts = [f"Found {len(evidence)} relevant reactions:", ""]
        for i, ev in enumerate(evidence, 1):
            parts.append(
                f"{i}. {ev.reaction_class} reaction "
                f"(yield: {ev.yield_value}%, "
                f"greenness: {ev.greenness_score:.1f if ev.greenness_score else 'N/A'})"
            )
        return "\n".join(parts)

    def _compute_confidence(self, evidence: List[Evidence]) -> float:
        if not evidence:
            return 0.0
        avg_relevance = sum(e.relevance_score for e in evidence) / len(evidence)
        result_penalty = min(len(evidence) / 5, 1.0)
        return avg_relevance * result_penalty

    def prepare_llm_context(self, retrieval_result: RetrievalResult, max_tokens: int = 2000) -> str:
        """Prepare formatted context for LLM prompt."""
        context_parts = [
            "# ChemReact Knowledge Base Evidence",
            "",
            f"Query Type: {retrieval_result.query_type.value}",
            f"Confidence: {retrieval_result.confidence:.2f}",
            f"MSE Subgraph Size: {retrieval_result.mse_subgraph_size}",
            "",
            "## Retrieved Reactions:",
            "",
        ]
        for i, ev in enumerate(retrieval_result.evidence, 1):
            context_parts.append(f"### Evidence {i} (Relevance: {ev.relevance_score:.2f})")
            context_parts.append(f"- **Reaction Class**: {ev.reaction_class}")
            context_parts.append(f"- **Reaction SMILES**: `{ev.reaction_smiles}`")
            if ev.conditions:
                context_parts.append(f"- **Conditions**: {json.dumps(ev.conditions, indent=2)}")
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