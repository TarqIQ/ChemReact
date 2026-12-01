# pipeline/__init__.py

"""ChemReact-KG construction pipeline (§2.6).

Pipeline stages:
1. Parse source into reaction SMILES, conditions and provenance
2. Standardise structures (ChEMBL pipeline + RDKit)
3. Atom-map with RXNMapper; record confidence
4. Extract templates with rdchiral; log failure taxonomy
5. Classify named reaction (RXNO); assign roles (ChEBI)
6. Attach mechanistic steps where a mechanism-source match exists
7. Deduplicate across sources by mapped-reaction hash
8. Materialise in Neo4j; record per-source node and edge counts

T1: Per-stage input/output/loss accounting (§2.6, §2.7)
T2: Per-source statistics with licence attribution (§2.1-2.3)
"""

from pipeline.kg_accounting import StageAccountant, PipelineAccounting
from pipeline.kg_statistics import SourceStatistics, KGStatistics

__all__ = [
    "StageAccountant",
    "PipelineAccounting",
    "SourceStatistics",
    "KGStatistics",
]
