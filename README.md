# ChemReact

Knowledge-Intensive Systems for Chemical Reasoning in Large Language Models — CARE-RAG + ChemReact-KG + fine-tuned LLaMA-3.1-8B-Instruct.

## Overview

ChemReact is a retrieval-augmented system for chemical reasoning that integrates:

- **ChemReact-KG**: Structured chemical knowledge graph (molecules, reactions, templates, mechanisms)
- **CARE-RAG**: Context-aware, classification-driven retrieval over the KG
- **Fine-tuned LLaMA-3.1-8B-Instruct**: QLoRA-adapted for chemical dialogue

The system answers chemistry questions by retrieving evidence from a structured knowledge graph and grounding LLM responses in retrieved chemical evidence — including reaction conditions, yields, greenness scores, and mechanistic pathways.

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/ChemReact/ChemReact.git
cd ChemReact
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Start Neo4j (optional, for full KG)

ChemReact can run in lightweight mode without Neo4j using embedded data. For full KG construction and retrieval:

```bash
docker compose up -d
```

This starts Neo4j on `bolt://localhost:7687` with the browser available at `http://localhost:7474`.

### 4. Run the pipeline

Build the knowledge graph:

```bash
python pipeline/main.py
```

Run end-to-end queries:

```bash
python -m care_rag.llm_integration --interactive
```

### 5. Start the API server

```bash
uvicorn api.server:app --reload
```

The API is served on `http://localhost:8000` with interactive docs at `/docs`.

### 6. Start the web interface

```bash
streamlit run web/app.py
```

---

## Project Structure

```
ChemReact/
├── README.md                      # This file
├── requirements.txt               # Python dependencies
├── kilo.json                      # Project configuration
├── chem_react_build_plan.txt      # Build plan specification
├── research_paper_5.txt           # Research paper reference
├── LICENSE                        # MIT License
├─
├── care_rag/                      # CARE-RAG retrieval engine
│   ├── __init__.py
│   ├── query_processor.py         # Query classification & entity extraction
│   ├── retrieval_engine.py        # Multi-stage retrieval over Neo4j KG
│   ├── context_optimizer.py       # Minimal sufficient evidence selection
│   └── llm_integration.py         # LLM backends (local QLoRA, OpenAI, mock)
│
├── pipeline/                      # KG construction pipeline (§2.6)
│   ├── __init__.py
│   ├── main.py                    # Pipeline orchestrator
│   ├── data_extraction.py         # Source data extraction
│   ├── molecule_standardization.py # RDKit standardization
│   ├── atom_mapping.py            # RXNMapper atom mapping + rdchiral templates
│   ├── mechanism_classification.py # Reaction mechanism classification
│   ├── condition_annotation.py    # Reaction condition annotation
│   ├── property_scoring.py        # Green chemistry scoring
│   ├── graph_population.py        # Neo4j population
│   ├── kg_accounting.py           # Per-stage T1 accounting
│   └── kg_statistics.py           # Per-source T2 statistics
│
├── training/                      # QLoRA fine-tuning (§1.3)
│   ├── __init__.py
│   └── finetune_chemllm.py        # QLoRA fine-tuning of Llama-3.1-8B
│
├── evaluation/                    # Benchmarking & metrics (§3.1-3.8)
│   ├── __init__.py
│   ├── metrics.py                 # SMILES validity, reaction accuracy, etc.
│   ├── harness.py                 # JSONL logging harness
│   ├── contamination.py           # Contamination control checks
│   ├── ablations.py               # Component ablation studies
│   └── metrics_evaluation.py      # Metric computation
│
├── api/                           # FastAPI REST server
│   ├── __init__.py
│   └── server.py
│
├── web/                           # Streamlit web interface
│   ├── __init__.py
│   └── app.py
│
├── scripts/                       # Data acquisition & measurement
│   ├── download_data.py           # Download data sources
│   ├── measure_simple.py          # QLoRA parameter computation
│   ├── measure_kg_pipeline.py     # KG pipeline measurement
│   ├── measure_memory_training.py # Training memory/time measurement
│   ├── measure_evaluation.py      # End-to-end evaluation
│   ├── measure_mechanism_uspto.py # USPTO-50k top-k + mechanism hold-out
│   ├── measure_contamination.py   # Contamination control
│   ├── measure_dedup_corpus.py    # Corpus dedup measurement
│   ├── measure_safety_data.py     # Safety data matching
│   ├── extract_kg_reactions.py    # Extract KG reactions for contamination
│   ├── fix_gold_reactions.py      # Convert molecular formulas to SMILES
│   └── run_all_measurements.py    # Orchestrate all measurements
│
├── data/
│   ├── raw/                       # Raw data sources (ORD .pb.gz, etc.)
│   ├── processed/                 # Processed intermediate data
│   └── ontologies/                # Ontology files (RXNO, ChEBI, etc.)
│
├── config/                        # Configuration files
│   ├── pipeline_config.yaml
│   └── training_config.yaml
│
├── logs/                          # Pipeline execution logs
├── output/                        # KG statistics and exported artefacts
├── logs/                          # Pipeline execution logs
│
├── VERIFIED_RESEARCH_RESULTS.md           # Verified results (transparent)
└── VERIFIED_RESEARCH_RESULTS_TRANSPARENT.md # Transparent version with explicit provenance labels
```

---

## Quick Start: Minimal Mode (No Neo4j Required)

Build a knowledge graph from sample data and export to JSON:

```bash
python pipeline/main.py
```

This will:
1. Parse reaction SMILES from data sources
2. Standardize molecules with RDKit
3. Extract reaction templates
4. Save KG statistics to `output/`

## CARE-RAG System

Query the knowledge graph:

```python
from care_rag.llm_integration import ChemReactSystem

system = ChemReactSystem(
    llm_backend="mock",  # Use "local" for QLoRA-fine-tuned Llama-3.1-8B
    neo4j_uri="bolt://localhost:7687",
)

response = system.query(
    "What is the product of the Heck reaction between bromobenzene and ethylene?",
    k=5,
    seed=42
)

print(response.answer)
print(f"Evidence items: {len(response.evidence_used)}")
```

## REST API

Start the FastAPI server:

```bash
python api/server.py
```

Or with uvicorn:

```bash
uvicorn api.server:app --reload
```

The API is served on `http://localhost:8000` with interactive docs at `/docs`.

### Example Request

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the product of the Heck reaction between bromobenzene and ethylene?", "max_evidence": 5}'
```

## Web Interface

Launch the Streamlit dashboard:

```bash
streamlit run web/app.py
```

## Fine-Tuning

Fine-tune LLaMA-3.1-8B with QLoRA:

```bash
python training/finetune_chemllm.py --dataset-path data/processed/train.jsonl --all-seeds
```

Key training parameters (see `config/training_config.yaml`):

| Parameter | Value |
|-----------|-------|
| Base model | meta-llama/Llama-3.1-8B-Instruct |
| Method | QLoRA |
| Quantization | 4-bit NF4, double quant, bf16 |
| LoRA rank (r) | 64 |
| LoRA alpha | 16 |
| LoRA dropout | 0.05 |
| Learning rate | 2e-4 |
| Warmup ratio | 0.03 |
| Per-device batch size | 4 |
| Gradient accumulation steps | 32 (effective batch 128) |
| Seeds | 42, 123, 456 |

---

## Evaluation

Run end-to-end evaluation:

```bash
python scripts/measure_evaluation.py --systems ChemReact Llama-zero-shot --test-sets 250_expert_queries
```

Results are logged to JSONL (§3.8) and tables T3–T5 are generated automatically.

## Data Sources

| Source | Type | Content |
|--------|------|---------|
| Open Reaction Database (ORD) | Protobuf (.pb.gz) | ~2M curated reactions |
| USPTO-50k | JSONL | Reaction SMILES |
| mech-USPTO-31K | JSONL | Mechanistic reaction steps |
| ChemSafetyBench | JSONL | Chemical safety QA |
| ChemBench | Parquet | Chemistry benchmark QA |

---

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

## Citation

If you use ChemReact in your research, please cite:

```bibtex
@misc{chemreact2026,
  title={ChemReact: Knowledge-Intensive Systems for Chemical Reasoning in Large Language Models},
  author={ChemReact Team},
  year={2026}
}
```
