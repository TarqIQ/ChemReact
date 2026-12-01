# care_rag/__init__.py

"""CARE-RAG: Context-Aware Retrieval Enhancement for Chemical Knowledge Graphs.

Implements the build plan §2.3 CARE-RAG algorithm:
- Query classification (task-aligned retrieval)
- Multi-stage evidence retrieval with minimal sufficient evidence (MSE) subgraph
- Hub-penalty weighting to suppress overrepresented nodes
- Integration with fine-tuned LLM for grounded generation
"""

from care_rag.query_processor import ChemicalQueryProcessor, QueryType
from care_rag.retrieval_engine import ContextAwareRetriever, Evidence, RetrievalResult
from care_rag.context_optimizer import ContextOptimizer
from care_rag.llm_integration import LLMInterface, LocalLLM, OpenAILLM, MockLLM, ChemReactSystem

__all__ = [
    "ChemicalQueryProcessor",
    "QueryType",
    "ContextAwareRetriever",
    "Evidence",
    "RetrievalResult",
    "ContextOptimizer",
    "LLMInterface",
    "LocalLLM",
    "OpenAILLM",
    "MockLLM",
    "ChemReactSystem",
]
