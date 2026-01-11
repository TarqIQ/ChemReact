#!/usr/bin/env python3
"""
ChemReact CARE-RAG System
Based on BioMed-KAI CARE-RAG© architecture

CARE-RAG: Context-Aware Retrieval Enhancement - Retrieval Augmented Generation
Adapted for chemical reaction optimization and synthesis planning
"""

import os
import json
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass
from enum import Enum

import numpy as np
from neo4j import GraphDatabase
from sentence_transformers import SentenceTransformer

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class QueryType(Enum):
    """Types of chemistry queries"""
    FORWARD_PREDICTION = "forward_prediction"
    RETROSYNTHESIS = "retrosynthesis"
    CONDITION_OPTIMIZATION = "condition_optimization"
    MECHANISM = "mechanism"
    REAGENT_SELECTION = "reagent_selection"
    GREEN_CHEMISTRY = "green_chemistry"
    GENERAL = "general"


@dataclass
class Evidence:
    """Evidence retrieved from KG"""
    reaction_id: str
    reaction_smiles: str
    reaction_class: str
    conditions: Dict
    yield_value: Optional[float]
    greenness_score: Optional[float]
    mechanism: Optional[str]
    relevance_score: float
    source: str = "ChemReact-KG"


@dataclass
class RetrievalResult:
    """Result from CARE-RAG retrieval"""
    query: str
    query_type: QueryType
    evidence: List[Evidence]
    context_summary: str
    confidence: float


class ChemicalQueryProcessor:
    """
    Process and classify chemical queries
    Similar to BioMed-KAI's query understanding layer
    """
    
    def __init__(self):
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
        # Query patterns for classification
        self.patterns = {
            QueryType.FORWARD_PREDICTION: [
                "what is the product", "predict the outcome", "what happens when",
                "reaction of", "what forms when"
            ],
            QueryType.RETROSYNTHESIS: [
                "how to make", "synthesize", "prepare", "synthesis of",
                "retrosynthesis", "synthetic route"
            ],
            QueryType.CONDITION_OPTIMIZATION: [
                "optimize", "improve", "better conditions", "best conditions",
                "increase yield", "higher yield"
            ],
            QueryType.MECHANISM: [
                "mechanism", "how does", "pathway", "steps",
                "intermediate", "transition state"
            ],
            QueryType.REAGENT_SELECTION: [
                "which reagent", "what catalyst", "choose", "select",
                "alternative reagent"
            ],
            QueryType.GREEN_CHEMISTRY: [
                "green", "sustainable", "environmentally friendly",
                "eco-friendly", "greener alternative"
            ]
        }
    
    def process(self, query: str) -> Dict:
        """Process and classify query"""
        query_lower = query.lower()
        
        # Classify query type
        query_type = self._classify_query(query_lower)
        
        # Extract chemical entities (simplified)
        entities = self._extract_entities(query)
        
        # Generate query embedding
        embedding = self.embedder.encode(query)
        
        return {
            'original_query': query,
            'query_type': query_type,
            'entities': entities,
            'embedding': embedding,
            'processed_query': query_lower
        }
    
    def _classify_query(self, query: str) -> QueryType:
        """Classify query type based on patterns"""
        scores = {}
        
        for qtype, patterns in self.patterns.items():
            score = sum(1 for pattern in patterns if pattern in query)
            scores[qtype] = score
        
        if max(scores.values()) > 0:
            return max(scores, key=scores.get)
        return QueryType.GENERAL
    
    def _extract_entities(self, query: str) -> Dict:
        """Extract chemical entities from query (simplified)"""
        entities = {
            'molecules': [],
            'reaction_types': [],
            'conditions': []
        }
        
        # Simple pattern matching (in production, use NER)
        reaction_types = ['heck', 'suzuki', 'grignard', 'aldol', 'diels-alder', 
                         'esterification', 'amide formation']
        
        query_lower = query.lower()
        for rxn_type in reaction_types:
            if rxn_type in query_lower:
                entities['reaction_types'].append(rxn_type)
        
        return entities


class ContextAwareRetriever:
    """
    Context-Aware Retrieval Engine
    Core of CARE-RAG - retrieves relevant evidence from Neo4j KG
    Implements multi-stage retrieval with reranking
    """
    
    def __init__(self, neo4j_uri: str, neo4j_user: str, neo4j_password: str):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        self.embedder = SentenceTransformer('all-MiniLM-L6-v2')
        
    def close(self):
        self.driver.close()
    
    def retrieve(self, processed_query: Dict, k: int = 5) -> List[Evidence]:
        """
        Multi-stage retrieval process:
        1. Coarse retrieval from KG
        2. Context-aware filtering
        3. Reranking
        4. Top-k selection
        """
        query_type = processed_query['query_type']
        
        # Stage 1: Coarse retrieval based on query type
        candidates = self._coarse_retrieval(processed_query, k * 3)  # Retrieve 3x for reranking
        
        # Stage 2: Context-aware filtering
        filtered = self._context_filter(candidates, processed_query)
        
        # Stage 3: Reranking
        reranked = self._rerank(filtered, processed_query)
        
        # Stage 4: Top-k selection
        return reranked[:k]
    
    def _coarse_retrieval(self, processed_query: Dict, k: int) -> List[Evidence]:
        """Retrieve initial candidates from Neo4j KG"""
        query_type = processed_query['query_type']
        entities = processed_query['entities']
        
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
            
            else:
                return self._retrieve_similar_reactions(session, processed_query, k)
    
    def _retrieve_forward_precedents(self, session, entities, k) -> List[Evidence]:
        """Retrieve reactions for forward prediction"""
        reaction_types = entities.get('reaction_types', [])
        
        if reaction_types:
            # Search by reaction class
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
            # General search
            result = session.run("""
                MATCH (r:Reaction)
                WHERE r.yield IS NOT NULL
                RETURN r
                ORDER BY r.yield DESC
                LIMIT $k
            """, k=k)
        
        return self._parse_evidence(result)
    
    def _retrieve_retro_precedents(self, session, entities, k) -> List[Evidence]:
        """Retrieve retrosynthetic routes"""
        reaction_types = entities.get('reaction_types', [])
        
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
    
    def _retrieve_condition_variations(self, session, entities, k) -> List[Evidence]:
        """Retrieve different conditions for same reaction type"""
        reaction_types = entities.get('reaction_types', [])
        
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
    
    def _retrieve_mechanisms(self, session, entities, k) -> List[Evidence]:
        """Retrieve mechanistic information"""
        reaction_types = entities.get('reaction_types', [])
        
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
    
    def _retrieve_green_reactions(self, session, k) -> List[Evidence]:
        """Retrieve environmentally friendly reactions"""
        result = session.run("""
            MATCH (r:Reaction)
            WHERE r.greenness_score > 70
            RETURN r
            ORDER BY r.greenness_score DESC
            LIMIT $k
        """, k=k)
        
        return self._parse_evidence(result)
    
    def _retrieve_similar_reactions(self, session, processed_query, k) -> List[Evidence]:
        """General similarity-based retrieval"""
        result = session.run("""
            MATCH (r:Reaction)
            RETURN r
            ORDER BY r.yield DESC
            LIMIT $k
        """, k=k)
        
        return self._parse_evidence(result)
    
    def _parse_evidence(self, result) -> List[Evidence]:
        """Parse Neo4j result into Evidence objects"""
        evidence_list = []
        
        for record in result:
            r = record.get('r')
            if r is None:
                continue
            
            # Extract conditions (handle different formats)
            conditions = {}
            if 'conditions' in r:
                conditions = r['conditions']
            else:
                # Build conditions from individual fields if available
                for field in ['solvent', 'temperature', 'catalyst', 'time']:
                    if field in r:
                        conditions[field] = r[field]
            
            evidence = Evidence(
                reaction_id=r.get('reaction_id', 'unknown'),
                reaction_smiles=r.get('reaction_smiles', ''),
                reaction_class=r.get('reaction_class', 'unknown'),
                conditions=conditions,
                yield_value=r.get('yield'),
                greenness_score=r.get('greenness_score'),
                mechanism=r.get('mechanism'),
                relevance_score=1.0  # Will be updated in reranking
            )
            
            evidence_list.append(evidence)
        
        return evidence_list
    
    def _context_filter(self, candidates: List[Evidence], processed_query: Dict) -> List[Evidence]:
        """Filter candidates based on context"""
        # Filter by query type constraints
        query_type = processed_query['query_type']
        
        filtered = []
        for evidence in candidates:
            # Apply context-specific filters
            if query_type == QueryType.GREEN_CHEMISTRY:
                if evidence.greenness_score and evidence.greenness_score > 60:
                    filtered.append(evidence)
            
            elif query_type == QueryType.CONDITION_OPTIMIZATION:
                if evidence.yield_value and evidence.yield_value > 50:
                    filtered.append(evidence)
            
            else:
                filtered.append(evidence)
        
        return filtered if filtered else candidates  # Return original if nothing passed filter
    
    def _rerank(self, candidates: List[Evidence], processed_query: Dict) -> List[Evidence]:
        """Rerank candidates based on semantic similarity and relevance"""
        query_embedding = processed_query['embedding']
        
        for evidence in candidates:
            # Create evidence text representation
            evidence_text = self._evidence_to_text(evidence)
            
            # Compute semantic similarity
            evidence_embedding = self.embedder.encode(evidence_text)
            similarity = np.dot(query_embedding, evidence_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(evidence_embedding)
            )
            
            # Combine with metadata scores
            metadata_score = self._compute_metadata_score(evidence, processed_query)
            
            # Final relevance score
            evidence.relevance_score = 0.6 * similarity + 0.4 * metadata_score
        
        # Sort by relevance score
        candidates.sort(key=lambda x: x.relevance_score, reverse=True)
        
        return candidates
    
    def _evidence_to_text(self, evidence: Evidence) -> str:
        """Convert evidence to text representation"""
        text_parts = [
            f"Reaction class: {evidence.reaction_class}",
            f"Reaction: {evidence.reaction_smiles}",
        ]
        
        if evidence.conditions:
            text_parts.append(f"Conditions: {evidence.conditions}")
        
        if evidence.yield_value:
            text_parts.append(f"Yield: {evidence.yield_value}%")
        
        if evidence.mechanism:
            text_parts.append(f"Mechanism: {evidence.mechanism}")
        
        return " | ".join(text_parts)
    
    def _compute_metadata_score(self, evidence: Evidence, processed_query: Dict) -> float:
        """Compute score based on metadata (yield, greenness, etc.)"""
        score = 0.5  # Base score
        
        # Boost for high yield
        if evidence.yield_value:
            score += min(evidence.yield_value / 200, 0.3)  # Max +0.3
        
        # Boost for high greenness
        if evidence.greenness_score:
            score += min(evidence.greenness_score / 200, 0.2)  # Max +0.2
        
        # Query-specific boosts
        query_type = processed_query['query_type']
        if query_type == QueryType.GREEN_CHEMISTRY and evidence.greenness_score:
            score += 0.2
        
        return min(score, 1.0)


class CARERAGEngine:
    """
    Main CARE-RAG Engine
    Context-Aware Retrieval Enhancement - Retrieval Augmented Generation
    
    Integrates:
    1. Query Processing
    2. Context-Aware Retrieval
    3. Evidence Optimization
    4. Response Generation (integration point for LLM)
    """
    
    def __init__(self, neo4j_uri: str = "bolt://localhost:7687",
                 neo4j_user: str = "neo4j",
                 neo4j_password: str = "chemreact123"):
        
        self.query_processor = ChemicalQueryProcessor()
        self.retriever = ContextAwareRetriever(neo4j_uri, neo4j_user, neo4j_password)
        
        logger.info("ChemReact CARE-RAG Engine initialized")
    
    def query(self, user_query: str, k: int = 5) -> RetrievalResult:
        """
        Main CARE-RAG query method
        
        Args:
            user_query: Natural language chemistry question
            k: Number of evidence items to retrieve
            
        Returns:
            RetrievalResult with evidence and context
        """
        logger.info(f"Processing query: {user_query}")
        
        # Step 1: Process query
        processed_query = self.query_processor.process(user_query)
        logger.info(f"Query type: {processed_query['query_type'].value}")
        
        # Step 2: Retrieve evidence
        evidence = self.retriever.retrieve(processed_query, k=k)
        logger.info(f"Retrieved {len(evidence)} evidence items")
        
        # Step 3: Generate context summary
        context_summary = self._generate_context_summary(evidence)
        
        # Step 4: Compute confidence
        confidence = self._compute_confidence(evidence)
        
        result = RetrievalResult(
            query=user_query,
            query_type=processed_query['query_type'],
            evidence=evidence,
            context_summary=context_summary,
            confidence=confidence
        )
        
        logger.info(f"Query completed with confidence: {confidence:.2f}")
        return result
    
    def _generate_context_summary(self, evidence: List[Evidence]) -> str:
        """Generate summary of retrieved evidence"""
        if not evidence:
            return "No relevant evidence found."
        
        summary_parts = [
            f"Found {len(evidence)} relevant reactions:",
            ""
        ]
        
        for i, ev in enumerate(evidence, 1):
            summary_parts.append(
                f"{i}. {ev.reaction_class} reaction "
                f"(yield: {ev.yield_value}%, "
                f"greenness: {ev.greenness_score:.1f if ev.greenness_score else 'N/A'})"
            )
        
        return "\n".join(summary_parts)
    
    def _compute_confidence(self, evidence: List[Evidence]) -> float:
        """Compute overall confidence in retrieval"""
        if not evidence:
            return 0.0
        
        # Average relevance score
        avg_relevance = sum(e.relevance_score for e in evidence) / len(evidence)
        
        # Penalize if few results
        result_penalty = min(len(evidence) / 5, 1.0)
        
        confidence = avg_relevance * result_penalty
        
        return confidence
    
    def prepare_llm_context(self, retrieval_result: RetrievalResult, 
                           max_tokens: int = 2000) -> str:
        """
        Prepare context for LLM prompt
        This is the integration point with LLaMA or other LLMs
        
        Args:
            retrieval_result: Result from CARE-RAG retrieval
            max_tokens: Maximum context tokens
            
        Returns:
            Formatted context string for LLM
        """
        context_parts = [
            "# ChemReact Knowledge Base Evidence",
            "",
            f"Query Type: {retrieval_result.query_type.value}",
            f"Confidence: {retrieval_result.confidence:.2f}",
            "",
            "## Retrieved Reactions:",
            ""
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
        
        # Truncate if too long (simple token approximation)
        if len(context.split()) > max_tokens:
            words = context.split()
            context = " ".join(words[:max_tokens]) + "\n\n[Context truncated...]"
        
        return context
    
    def close(self):
        """Close connections"""
        self.retriever.close()


def main():
    """Demo usage of ChemReact CARE-RAG"""
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║         ChemReact CARE-RAG System                         ║
    ║  Context-Aware Retrieval Enhancement for Chemistry        ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    
    # Initialize CARE-RAG
    care_rag = CARERAGEngine(
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="chemreact123"
    )
    
    # Example queries
    queries = [
        "How do I make aspirin?",
        "What are green alternatives for esterification?",
        "Optimize the Heck reaction conditions",
        "What is the mechanism of the Diels-Alder reaction?",
        "Best conditions for C-C bond formation"
    ]
    
    print("\n" + "="*60)
    print("Running Example Queries")
    print("="*60 + "\n")
    
    for query in queries:
        print(f"\n📝 Query: {query}")
        print("-" * 60)
        
        # Retrieve evidence
        result = care_rag.query(query, k=3)
        
        # Print results
        print(f"Query Type: {result.query_type.value}")
        print(f"Confidence: {result.confidence:.2f}")
        print(f"\nEvidence ({len(result.evidence)} items):")
        
        for i, evidence in enumerate(result.evidence, 1):
            print(f"\n  {i}. {evidence.reaction_class}")
            print(f"     Yield: {evidence.yield_value}%")
            print(f"     Greenness: {evidence.greenness_score:.1f if evidence.greenness_score else 'N/A'}")
            print(f"     Relevance: {evidence.relevance_score:.3f}")
        
        # Show LLM context (first 500 chars)
        llm_context = care_rag.prepare_llm_context(result)
        print(f"\n  LLM Context (preview):")
        print(f"  {llm_context[:500]}...")
        
        print("\n" + "="*60)
    
    care_rag.close()
    print("\n✅ Demo complete!")


if __name__ == '__main__':
    main()