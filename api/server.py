# api/server.py

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from chemreact_system import ChemReact
import uvicorn

app = FastAPI(title="ChemReact API")

# Initialize ChemReact
chemreact = ChemReact(
    chemllm_path="chemllm_finetuned",
    neo4j_uri="bolt://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="password"
)

class QueryRequest(BaseModel):
    query: str
    max_evidence: int = 5

class QueryResponse(BaseModel):
    query: str
    response: str
    evidence_count: int
    evidence: list

@app.post("/query", response_model=QueryResponse)
async def process_query(request: QueryRequest):
    """Process chemical synthesis query"""
    
    try:
        result = chemreact.process_query(
            request.query,
            max_evidence=request.max_evidence
        )
        
        return QueryResponse(
            query=result['query'],
            response=result['response'],
            evidence_count=len(result['evidence']),
            evidence=result['evidence']
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy"}

if __name__ == '__main__':
    uvicorn.run(app, host="0.0.0.0", port=8000)