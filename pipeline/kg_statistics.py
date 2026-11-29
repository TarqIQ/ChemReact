# pipeline/kg_statistics.py

"""T2 — KG statistics by source (§2.1–2.3).

Records per-source reaction/molecule/mechanism/edge counts with licence attribution.
Sources per build plan §2.1-2.3:
  USPTO-LLM, Lowe USPTO, USPTO-50k, USPTO-MIT, Open Reaction Database,
  Journal SI (JACS, JOC, JMC), mech-USPTO-31K, Reactron, PMechDB, FlowER,
  PubChem, ChEMBL, ChEBI
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


# Source licence attributions per build plan §2.1-2.3
SOURCE_LICENCES = {
    "USPTO-LLM": "USPTO base data public domain",
    "Lowe USPTO": "Public domain",
    "USPTO-50k": "Public domain",
    "USPTO-MIT": "Public domain",
    "Open Reaction Database": "Data CC-BY-SA — check before redistributing",
    "Journal SI (JACS, JOC, JMC)": "Confirm TDM rights with library",
    "mech-USPTO-31K": "Check deposit terms (DOI 10.1038/s41597-024-03709-y)",
    "Reactron": "Check (arXiv:2503.10197)",
    "PMechDB": "Check (UCI PMechDB portal)",
    "FlowER": "Check (Joung et al. 2025)",
    "PubChem": "Check (PUG-REST API terms)",
    "ChEMBL": "Check (EBI terms)",
    "ChEBI": "Check (EBI OBO + OWL terms)",
    "ChemSafetyBench": "Check (PUG-REST API terms)",
    "ChemBench": "Check (paper licence)",
}

SOURCE_ORDER = [
    "USPTO-50k",
    "mech-USPTO-31K",
    "Open Reaction Database",
    "PMechDB",
]


@dataclass
class SourceRecord:
    """Per-source statistics record."""
    source: str
    reactions: int = 0
    molecule_nodes: int = 0
    mechanism_step_nodes: int = 0
    edges: int = 0
    licence: str = ""
    notes: str = ""

    def to_dict(self) -> Dict:
        return asdict(self)


class SourceStatistics:
    """Tracks per-source KG statistics with licence attribution."""

    def __init__(self):
        self.records: Dict[str, SourceRecord] = {}
        for source in SOURCE_ORDER:
            self.records[source] = SourceRecord(
                source=source, licence=SOURCE_LICENCES.get(source, "Unknown")
            )

    def update(
        self,
        source: str,
        reactions: int = 0,
        molecule_nodes: int = 0,
        mechanism_step_nodes: int = 0,
        edges: int = 0,
        notes: Optional[str] = None,
    ) -> None:
        """Update statistics for a source."""
        if source not in self.records:
            self.records[source] = SourceRecord(
                source=source,
                licence=SOURCE_LICENCES.get(source, "Unknown"),
            )
        rec = self.records[source]
        rec.reactions += reactions
        rec.molecule_nodes += molecule_nodes
        rec.mechanism_step_nodes += mechanism_step_nodes
        rec.edges += edges
        if notes:
            rec.notes = notes

    def set(self, source: str, **kwargs) -> None:
        """Set (replace) statistics for a source."""
        if source not in self.records:
            self.records[source] = SourceRecord(
                source=source,
                licence=SOURCE_LICENCES.get(source, "Unknown"),
            )
        for key, value in kwargs.items():
            if hasattr(self.records[source], key):
                setattr(self.records[source], key, value)

    def get(self, source: str) -> Optional[SourceRecord]:
        return self.records.get(source)

    def get_all(self) -> List[SourceRecord]:
        """Get all records in canonical source order."""
        ordered = []
        for source in SOURCE_ORDER:
            if source in self.records:
                ordered.append(self.records[source])
        # Add any sources not in canonical order
        for source, rec in self.records.items():
            if source not in SOURCE_ORDER:
                ordered.append(rec)
        return ordered

    def totals(self) -> SourceRecord:
        """Compute aggregated totals across all sources."""
        total = SourceRecord(source="Total")
        for rec in self.records.values():
            total.reactions += rec.reactions
            total.molecule_nodes += rec.molecule_nodes
            total.mechanism_step_nodes += rec.mechanism_step_nodes
            total.edges += rec.edges
        return total

    def to_table(self) -> List[Dict]:
        """Export as table rows (for T2 report)."""
        rows = [r.to_dict() for r in self.get_all()]
        total = self.totals()
        rows.append(total.to_dict())
        return rows

    def save(self, path: str) -> None:
        """Save statistics to JSON file."""
        data = {
            "generated_at": datetime.now().isoformat(),
            "sources": [r.to_dict() for r in self.get_all()],
            "totals": self.totals().to_dict(),
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"KG statistics saved to {path}")


class KGStatistics:
    """Convenience wrapper combining T1 accounting and T2 source statistics."""

    def __init__(self, accounting_log_path: Optional[str] = None):
        from pipeline.kg_accounting import PipelineAccounting
        self.accounting = PipelineAccounting(log_path=accounting_log_path)
        self.sources = SourceStatistics()

    def save_all(
        self,
        accounting_path: str,
        statistics_path: str,
    ) -> None:
        """Save both T1 and T2 reports."""
        self.accounting.save(accounting_path)
        self.sources.save(statistics_path)
