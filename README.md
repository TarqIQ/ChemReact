# ChemReact

**AI-Powered Chemical Synthesis Assistant with Knowledge Graph-Grounded Retrieval-Augmented Generation**

ChemReact is an end-to-end system that constructs a chemical reaction knowledge graph (ChemReact-KG) from open-source reaction databases, then uses a **CARE-RAG** (Context-Aware Retrieval Enhancement – Retrieval Augmented Generation) pipeline to answer natural-language chemistry questions with evidence-backed, mechanistically grounded responses.

---

## Table of Contents

- [Overview](#overview)
- [Architecture](#architecture)
- [Key Features](#key-features)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Usage](#usage)
  - [Building the Knowledge Graph](#building-the-knowledge-graph)
  - [Running the CARE-RAG System](#running-the-care-rag-system)
  - [REST API](#rest-api)
  - [Web Interface](#web-interface)
  - [Fine-Tuning ChemLLM](#fine-tuning-chemllm)
- [Data Sources](#data-sources)
- [Knowledge Graph Schema](#knowledge-graph-schema)
- [Configuration](#configuration)
- [Evaluation](#evaluation)
- [License](#license)

---

## Overview

ChemReact bridges the gap between structured chemical knowledge and large language models. Rather than relying on an LLM's parametric memory alone, every answer is grounded in evidence retrieved from a purpose-built Neo4j knowledge graph containing reactions, molecules, templates, conditions, mechanisms, and green-chemistry scores.

The system supports:

- **Forward reaction prediction** — predict products given reactants and conditions
- **Retrosynthetic planning** — propose synthetic routes to a target molecule
- **Condition optimisation** — recommend optimal solvents, catalysts, and temperatures
- **Mechanism elucidation** — retrieve mechanistic pathways for reaction classes
- **Green chemistry assessment** — score and rank reactions by environmental impact

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        User Query                               │
│   "How can I synthesize aspirin using green chemistry?"         │
└──────────────────────────┬──────────────────────────────────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Query Processor      │  ← classify, extract entities
              │   (NLP + RDKit)        │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   CARE-RAG Retriever   │  ← multi-stage retrieval
              │   (Neo4j + Embeddings) │     coarse → filter → rerank
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Context Optimiser    │  ← select minimal sufficient
              │   (BERT relevance)     │     evidence within token budget
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   LLM Generation       │  ← LLaMA 3 / GPT-4 / ChemLLM
              │   (Evidence-grounded)  │
              └────────────┬───────────┘
                           │
                           ▼
              ┌────────────────────────┐
              │   Structured Response  │  ← answer + evidence + confidence
              └────────────────────────┘
```

---

## Key Features

| Capability | Description |
|---|---|
| **Multi-source KG construction** | Ingest reactions from the Open Reaction Database (ORD), RXNO ontology, Organic Syntheses, and ChemSpider |
| **Molecule standardisation** | Canonical SMILES, InChI/InChIKey, and 12+ computed descriptors via RDKit |
| **Atom-to-atom mapping** | Attention-guided mapping with RXNMapper and template extraction with Chython |
| **Mechanism classification** | Rule-based and model-based (MechFinder-style) reaction mechanism labelling |
| **Green chemistry scoring** | Reactions scored against the 12 Principles of Green Chemistry (solvent hazard, atom economy, metal catalyst usage) |
| **CARE-RAG retrieval** | Context-aware, multi-stage retrieval with semantic reranking over the Neo4j KG |
| **LLM integration** | Pluggable backends — local LLaMA 3 (LoRA fine-tuned), OpenAI GPT-4, or mock for testing |
| **Tanimoto similarity edges** | Molecular fingerprint similarity stored directly in the graph for analogue searching |
| **Active learning loop** | Feedback collection and data-augmentation suggestions for continuous improvement |
| **REST API & Web UI** | FastAPI service + Streamlit dashboard for interactive querying |

---

## Project Structure

```
ChemReact/
├── chemreact_system.py          # Top-level system integrating CARE-RAG + LLM
├── build_kg.py                  # Full-scale KG construction pipeline (ORD + Neo4j)
├── build_minimal_kg.py          # Lightweight KG builder (works with minimal deps)
│
├── care_rag/                    # CARE-RAG retrieval system
│   ├── chemreact_care_rag.py    #   Main CARE-RAG engine (query → retrieve → context)
│   ├── query_processor.py       #   Chemical query parsing and classification
│   ├── retrieval_engine.py      #   KG evidence retrieval (Cypher + embeddings)
│   ├── context_optimizer.py     #   Token-budget-aware evidence selection
│   └── llm_integration.py       #   LLM backends (local / OpenAI / mock)
│
├── pipeline/                    # KG construction pipeline stages
│   ├── main.py                  #   Orchestrator with batch processing
│   ├── data_extraction.py       #   ORD, RXNO, ChemSpider, Org. Synth. extractors
│   ├── molecule_standardization.py  # SMILES canonicalisation + descriptors
│   ├── atom_mapping.py          #   RXNMapper atom mapping + Chython templates
│   ├── mechanism_classification.py  # Mechanism labelling
│   ├── condition_annotation.py  #   Regex + ontology condition parsing
│   ├── property_scoring.py      #   Green chemistry & complexity scoring
│   └── graph_population.py      #   Neo4j Cypher writer (nodes, edges, similarity)
│
├── training/                    # LLM fine-tuning
│   ├── finetune_chemllm.py      #   LoRA fine-tuning of LLaMA 3 for chemistry
│   ├── prepare_dataset.py       #   QA-pair generation from reaction data
│   └── active_learning.py       #   Feedback-driven improvement loop
│
├── evaluation/                  # Benchmarking & metrics
│   ├── benchmarks.py            #   Forward prediction, retrosynthesis, condition eval
│   └── metrics.py               #   Tanimoto similarity, condition overlap, greenness
│
├── feedback/
│   └── collector.py             # User feedback collection
│
├── api/
│   └── server.py                # FastAPI REST endpoint
│
├── web/
│   └── app.py                   # Streamlit web interface
│
├── scripts/                     # Data acquisition helpers
│   ├── download_ord_data.sh     #   Parallel ORD .pb.gz downloader (Linux/macOS)
│   ├── download_ord_data.bat    #   ORD downloader (Windows)
│   ├── download_ord_data.ps1    #   ORD downloader (PowerShell)
│   ├── download_ord.py          #   Python ORD downloader
│   ├── scrape_chemspider.py     #   ChemSpider scraper
│   └── scrape_orgsyn.py         #   Organic Syntheses scraper
│
├── config/
│   └── pipeline_config.yaml     # Central pipeline configuration
│
├── data/
│   ├── raw/                     # Raw input data (ORD .pb.gz, sample JSON)
│   ├── processed/               # Intermediate CSVs from pipeline stages
│   └── ontologies/              # Reagent, solvent, mechanism taxonomies + RXNO
│
├── output/                      # KG statistics and exported artefacts
├── logs/                        # Pipeline execution logs
├── docker-compose.yml           # Neo4j Docker service
├── requirements.txt             # Python dependencies
└── LICENSE                      # MIT License
```

---

## Prerequisites

- **Python** 3.9+
- **Neo4j** 5.x (via Docker or standalone) — optional for minimal mode
- **Conda** (recommended for RDKit installation)

---

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/TarqIQ/ChemReact.git
cd ChemReact
```

### 2. Create a Conda environment (recommended)

```bash
conda create -n chemreact python=3.10 -y
conda activate chemreact
conda install -c conda-forge rdkit -y
```

### 3. Install Python dependencies

```bash
pip install -r requirements.txt
```

### 4. Start Neo4j

Using Docker (recommended):

```bash
docker compose up -d
```

This starts a Neo4j instance on `bolt://localhost:7687` with the browser available at `http://localhost:7474`.

### 5. Download ORD data (optional — for full-scale KG)

```bash
# Linux / macOS
bash scripts/download_ord_data.sh

# Windows
scripts\download_ord_data.bat

# Python (cross-platform)
python scripts/download_ord.py
```

---

## Quick Start

### Minimal mode (no Neo4j required)

Build a small knowledge graph from sample data and export to JSON:

```bash
python build_minimal_kg.py
```

This will:
1. Load sample reactions from `data/raw/sample_reactions.json`
2. Standardise molecules with RDKit
3. Extract reaction templates
4. Save the KG as JSON files in `output/`

### Full pipeline (requires Neo4j)

```bash
python build_kg.py
```

Or with a reaction limit for testing:

```bash
python build_kg.py --ord-limit 500
```

---

## Usage

### Building the Knowledge Graph

The pipeline runs in five phases:

| Phase | Description | Output |
|---|---|---|
| 1. Data Extraction | Parse ORD protobuf files + sample JSON | `data/processed/01_extracted_reactions.csv` |
| 2. Molecule Standardisation | Canonical SMILES, InChI, molecular descriptors | `data/processed/02_molecules.csv` |
| 3. Template Extraction | Reaction class templates with statistics | `data/processed/03_templates.csv` |
| 4. Property Scoring | Green chemistry scores for each reaction | `data/processed/04_reactions_scored.csv` |
| 5. Graph Population | Write nodes and edges to Neo4j | Neo4j database |

For production workloads with batched processing:

```bash
cd pipeline
python main.py
```

The pipeline orchestrator (`pipeline/main.py`) supports configurable batch sizes for reactions, molecules, and Neo4j writes, along with parallel workers for molecule standardisation and atom mapping.

### Running the CARE-RAG System

**Interactive mode:**

```bash
cd care_rag
python llm_integration.py --interactive
```

**Demo with example queries:**

```bash
python care_rag/llm_integration.py
```

**Programmatic usage:**

```python
from chemreact_system import ChemReact

system = ChemReact(
    chemllm_path="chemllm_finetuned",
    neo4j_uri="bolt://localhost:7687",
    neo4j_user="neo4j",
    neo4j_password="password"
)

result = system.process_query(
    "How can I synthesize aspirin from salicylic acid using green chemistry principles?"
)

print(result['response'])
print(f"Evidence items: {len(result['evidence'])}")
```

### REST API

Start the FastAPI server:

```bash
python api/server.py
```

The API is served on `http://localhost:8000`. Interactive docs are available at `/docs`.

**Example request:**

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "What is the product of the Heck reaction between bromobenzene and ethylene?", "max_evidence": 5}'
```

**Endpoints:**

| Method | Path | Description |
|---|---|---|
| `POST` | `/query` | Process a chemical synthesis query |
| `GET` | `/health` | Health check |

### Web Interface

Launch the Streamlit dashboard:

```bash
streamlit run web/app.py
```

The UI provides:
- Free-text chemistry question input
- Adjustable evidence retrieval depth
- Expandable evidence panels with full reaction details
- Pre-loaded example queries

### Fine-Tuning ChemLLM

Fine-tune LLaMA 3 on chemistry QA data using LoRA:

```bash
python training/finetune_chemllm.py
```

Key training parameters (configurable in `training/finetune_chemllm.py`):

| Parameter | Default |
|---|---|
| Base model | `meta-llama/Llama-3-7B` |
| LoRA rank | 16 |
| LoRA alpha | 32 |
| Target modules | `q_proj`, `v_proj` |
| Learning rate | 2e-4 |
| Epochs | 3 |
| Quantisation | 8-bit |

---

## Data Sources

| Source | Type | Content |
|---|---|---|
| [Open Reaction Database (ORD)](https://open-reaction-database.org/) | Protobuf (`.pb.gz`) | ~2M curated reactions with conditions, yields, and procedure text |
| [RXNO Ontology](http://www.rsc.org/ontologies/RXNO/) | OWL | Named reaction classifications |
| [Organic Syntheses](http://www.orgsyn.org/) | Web scrape | Peer-reviewed, checked procedures |
| [ChemSpider](https://www.chemspider.com/) | API | Molecular data and reaction references |
| Sample data | JSON | Built-in sample reactions for testing |

---

## Knowledge Graph Schema

### Node Types

| Label | Key Properties |
|---|---|
| `Molecule` | `smiles`, `inchi`, `inchikey`, `molecular_weight`, `formula`, `logp`, `tpsa`, `fingerprint` |
| `Reaction` | `reaction_id`, `reaction_smiles`, `reaction_class`, `mechanism_type`, `yield`, `greenness_score`, `temperature_value`, `condition_text` |
| `Template` | `template_id`, `reaction_class`, `count`, `avg_yield` |

### Relationship Types

| Relationship | From → To | Description |
|---|---|---|
| `REACTANT_IN` | Molecule → Reaction | Molecule is a reactant |
| `PRODUCT_OF` | Molecule → Reaction | Molecule is a product |
| `SOLVENT_IN` | Molecule → Reaction | Molecule used as solvent |
| `CATALYST_FOR` | Molecule → Reaction | Molecule used as catalyst |
| `MATCHES_TEMPLATE` | Reaction → Template | Reaction matches a template |
| `SIMILAR_TO` | Molecule → Molecule | Tanimoto similarity ≥ threshold (default 0.7) |

---

## Configuration

All pipeline settings are centralised in `config/pipeline_config.yaml`:

- **Data sources** — toggle ORD, RXNO, ChemSpider, Organic Syntheses
- **Processing options** — atom mapping method, template radius, mechanism classification
- **Neo4j connection** — URI, credentials, batch sizes, similarity threshold
- **Output** — intermediate file format, log level, statistics path
- **Performance** — worker count, chunk size, memory limit

---

## Evaluation

The `evaluation/` module provides benchmarks for:

- **Forward prediction accuracy** — predicted vs. ground-truth products (InChIKey match)
- **Retrosynthetic planning** — route validity assessment
- **Condition recommendation quality** — overlap scoring for solvent, catalyst, temperature, and time
- **Chemical metrics** — Tanimoto similarity, template accuracy, greenness scoring

---

## License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.

Copyright (c) 2026 TarqIQ
