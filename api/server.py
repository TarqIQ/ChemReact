# api/server.py

"""FastAPI REST server for ChemReact.

Endpoints:
  POST /query   — Process a chemical synthesis query
  GET  /health  — Health check
"""

import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from care_rag.llm_integration import ChemReactSystem, ChemReactResponse

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="ChemReact API", version="1.0.0")

# Initialize ChemReact system (mock backend by default; use "local" or "openai" for real LLM)
chemreact = ChemReactSystem(
    llm_backend="mock",
    llm_model_path="meta-llama/Llama-3.1-8B-Instruct",
    neo4j_uri="bolt://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="password",
)


class QueryRequest(BaseModel):
    query: str
    max_evidence: int = 5
    seed: Optional[int] = None


class EvidenceItem(BaseModel):
    reaction_id: str
    reaction_smiles: str
    reaction_class: str
    relevance_score: float


class QueryResponse(BaseModel):
    query: str
    query_type: str
    response: str
    evidence_count: int
    evidence: List[EvidenceItem]
    confidence: float
    latency_ms: Optional[int] = None
    model_checkpoint: Optional[str] = None


@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process chemical synthesis query."""
    try:
        response: ChemReactResponse = chemreact.query(
            user_query=request.query,
            k=request.max_evidence,
            seed=request.seed,
        )

        evidence_items = [
            EvidenceItem(
                reaction_id=e.reaction_id,
                reaction_smiles=e.reaction_smiles,
                reaction_class=e.reaction_class,
                relevance_score=e.relevance_score,
            )
            for e in (response.evidence_used or [])
        ]

        return QueryResponse(
            query=response.query,
            query_type=response.query_type,
            response=response.answer,
            evidence_count=response.evidence_count,
            evidence=evidence_items,
            confidence=response.confidence,
            latency_ms=response.latency_ms,
            model_checkpoint=response.model_checkpoint,
        )
    except Exception as e:
        logger.error(f"Query error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/health")
async def health_check():
    """Health check endpoint."""
    return {"status": "healthy", "system": "ChemReact"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
