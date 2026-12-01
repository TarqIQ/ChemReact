# pipeline/kg_accounting.py

"""T1 — KG pipeline accounting (§2.6, §2.7).

Records per-stage: input count, output count, lost, main reasons for loss.
Stages per §2.6 pipeline order:
  1. Parse to reaction SMILES, conditions, provenance
  2. Standardise (ChEMBL pipeline + RDKit)
  3. Atom-map with RXNMapper (record confidence)
  4. Extract templates with rdchiral (failure taxonomy: mapping ambiguity / multi-component / no atom change)
  5. Classify (RXNO) and assign roles (ChEBI)
  6. Attach mechanistic steps
  7. Deduplicate by mapped-reaction hash
  8. Load into Neo4j
"""

import json
import logging
from dataclasses import dataclass, field, asdict
from datetime import datetime
from typing import Dict, List, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


@dataclass
class StageRecord:
    """Single stage accounting record."""
    stage: int
    stage_name: str
    input_count: int
    output_count: int
    lost: int
    reasons: List[str] = field(default_factory=list)
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())
    details: Dict = field(default_factory=dict)

    @property
    def loss_rate(self) -> float:
        if self.input_count == 0:
            return 0.0
        return self.lost / self.input_count

    def to_dict(self) -> Dict:
        return asdict(self)


class StageAccountant:
    """Tracks per-stage input/output/loss accounting for the KG pipeline."""

    def __init__(self, log_path: Optional[str] = None):
        self.records: List[StageRecord] = []
        self.log_path = log_path
        self._stage_counters: Dict[int, Dict] = {}

    def start_stage(self, stage: int, stage_name: str, input_count: int) -> None:
        """Begin tracking a stage."""
        self._stage_counters[stage] = {
            "stage_name": stage_name,
            "input_count": input_count,
            "output_count": 0,
            "lost": 0,
            "reasons": [],
            "details": {},
        }
        logger.info(
            f"Stage {stage} ({stage_name}): starting with {input_count} inputs"
        )

    def record_output(
        self,
        stage: int,
        output_count: int,
        lost: int = 0,
        reasons: Optional[List[str]] = None,
        details: Optional[Dict] = None,
    ) -> None:
        """Record stage completion."""
        if stage not in self._stage_counters:
            raise ValueError(f"Stage {stage} not started")

        counter = self._stage_counters[stage]
        counter["output_count"] = output_count
        counter["lost"] = lost
        counter["reasons"] = reasons or []
        counter["details"] = details or {}

        record = StageRecord(
            stage=stage,
            stage_name=counter["stage_name"],
            input_count=counter["input_count"],
            output_count=output_count,
            lost=lost,
            reasons=counter["reasons"],
            details=counter["details"],
        )
        self.records.append(record)

        logger.info(
            f"Stage {stage} ({counter['stage_name']}): "
            f"input={counter['input_count']}, output={output_count}, "
            f"lost={lost} ({record.loss_rate:.1%})"
        )

        if self.log_path:
            self._write_log()

    def get_record(self, stage: int) -> Optional[StageRecord]:
        """Get the record for a specific stage."""
        for r in self.records:
            if r.stage == stage:
                return r
        return None

    def get_all_records(self) -> List[StageRecord]:
        """Get all stage records."""
        return self.records

    def to_table(self) -> List[Dict]:
        """Export records as table rows (for T1 report)."""
        return [r.to_dict() for r in self.records]

    def save(self, path: str) -> None:
        """Save accounting to JSON file."""
        data = {
            "generated_at": datetime.now().isoformat(),
            "total_stages": len(self.records),
            "records": [r.to_dict() for r in self.records],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        logger.info(f"Pipeline accounting saved to {path}")

    def _write_log(self) -> None:
        if not self.log_path:
            return
        try:
            self.save(self.log_path)
        except Exception as e:
            logger.warning(f"Failed to write accounting log: {e}")


class PipelineAccounting:
    """Convenience wrapper for the full pipeline accounting with named stages."""

    STAGE_NAMES = {
        1: "Parse to reaction SMILES, conditions, provenance",
        2: "Standardise (ChEMBL pipeline + RDKit)",
        3: "Atom-map with RXNMapper (record confidence)",
        4: "Extract templates with rdchiral (failure taxonomy)",
        5: "Classify (RXNO) and assign roles (ChEBI)",
        6: "Attach mechanistic steps",
        7: "Deduplicate by mapped-reaction hash",
        8: "Load into Neo4j",
    }

    def __init__(self, log_path: Optional[str] = None):
        self.accountant = StageAccountant(log_path=log_path)

    def start(self, stage: int, input_count: int) -> None:
        name = self.STAGE_NAMES.get(stage, f"Stage {stage}")
        self.accountant.start_stage(stage, name, input_count)

    def finish(
        self,
        stage: int,
        output_count: int,
        lost: int = 0,
        reasons: Optional[List[str]] = None,
        details: Optional[Dict] = None,
    ) -> None:
        self.accountant.record_output(
            stage, output_count, lost, reasons, details
        )

    def save(self, path: str) -> None:
        self.accountant.save(path)

    def to_table(self) -> List[Dict]:
        return self.accountant.to_table()
