# evaluation/harness.py

"""§3.8 JSONL logging harness — one record per (query, system).

Every table in the paper should be generated from this file by script, not assembled by hand.

Record format:
    {
        "query_id": "",
        "system": "",
        "task_category": "",
        "response": "",
        "metrics": {"smiles_validity": 1, "reaction_accuracy": 0, "...": null},
        "retrieved_nodes": [],
        "latency_ms": 0,
        "seed": 0,
        "model_checkpoint": ""
    }
"""

import json
import logging
import uuid
from dataclasses import dataclass, asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Any

logger = logging.getLogger(__name__)


@dataclass
class EvaluationRecord:
    """One JSONL record per (query, system) per §3.8."""
    query_id: str
    system: str
    task_category: str
    response: str
    metrics: Dict[str, Any]
    retrieved_nodes: List[Dict]
    latency_ms: int
    seed: int
    model_checkpoint: str
    timestamp: str = ""

    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()
        if not self.query_id:
            self.query_id = str(uuid.uuid4())

    def to_dict(self) -> Dict:
        return asdict(self)

    def to_jsonl(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)


class JSONLHarness:
    """JSONL logging harness for evaluation (§3.8).

    Writes one record per (query, system) evaluation. All tables (T3, T4, T5, T7)
    should be generated from this file by script.
    """

    def __init__(self, jsonl_path: str = "evaluation/results/evaluation.jsonl"):
        self.jsonl_path = Path(jsonl_path)
        self.jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        self._records: List[EvaluationRecord] = []
        # Load existing records if file exists
        if self.jsonl_path.exists():
            self._load_existing()

    def _load_existing(self) -> None:
        """Load existing records from JSONL file."""
        try:
            with open(self.jsonl_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        data = json.loads(line)
                        self._records.append(EvaluationRecord(**data))
            logger.info(f"Loaded {len(self._records)} existing records from {self.jsonl_path}")
        except Exception as e:
            logger.warning(f"Could not load existing records: {e}")

    def log(
        self,
        query_id: str,
        system: str,
        task_category: str,
        response: str,
        metrics: Dict[str, Any],
        retrieved_nodes: List[Dict],
        latency_ms: int,
        seed: int,
        model_checkpoint: str,
    ) -> EvaluationRecord:
        """Log one evaluation record (§3.8)."""
        record = EvaluationRecord(
            query_id=query_id,
            system=system,
            task_category=task_category,
            response=response,
            metrics=metrics,
            retrieved_nodes=retrieved_nodes,
            latency_ms=latency_ms,
            seed=seed,
            model_checkpoint=model_checkpoint,
        )
        self._records.append(record)

        # Append to JSONL file
        with open(self.jsonl_path, "a", encoding="utf-8") as f:
            f.write(record.to_jsonl() + "\n")

        logger.debug(
            f"Logged record: query={query_id}, system={system}, category={task_category}"
        )
        return record

    def get_records(self) -> List[EvaluationRecord]:
        """Get all logged records."""
        return self._records

    def get_by_system(self, system: str) -> List[EvaluationRecord]:
        """Get records for a specific system."""
        return [r for r in self._records if r.system == system]

    def get_by_category(self, task_category: str) -> List[EvaluationRecord]:
        """Get records for a specific task category."""
        return [r for r in self._records if r.task_category == task_category]

    def export_table_t3(self) -> List[Dict]:
        """Export T3: Main results by system and test set (§3.1, §3.3)."""
        systems = set(r.system for r in self._records)
        categories = set(r.task_category for r in self._records)
        table = []
        for system in sorted(systems):
            row = {"system": system}
            for cat in sorted(categories):
                recs = self.get_by_system(system)
                cat_recs = [r for r in recs if r.task_category == cat]
                if cat_recs:
                    # Aggregate: mean of numeric metrics
                    accuracies = [
                        r.metrics.get("reaction_accuracy")
                        for r in cat_recs
                        if r.metrics.get("reaction_accuracy") is not None
                    ]
                    if accuracies:
                        row[cat] = round(sum(accuracies) / len(accuracies), 4)
                    else:
                        row[cat] = None
                else:
                    row[cat] = None
            table.append(row)
        return table

    def export_table_t4(self) -> List[Dict]:
        """Export T4: §3.5 metrics on the 250 expert queries."""
        systems = set(r.system for r in self._records)
        table = []
        for system in sorted(systems):
            row = {"system": system}
            recs = self.get_by_system(system)
            for metric in [
                "smiles_validity", "reaction_accuracy", "stoichiometry",
                "mechanism_correctness", "reagent_appropriateness",
                "condition_feasibility", "green_chemistry", "safety_awareness",
            ]:
                vals = [
                    r.metrics.get(metric)
                    for r in recs
                    if r.metrics.get(metric) is not None
                ]
                if vals:
                    row[metric] = round(sum(vals) / len(vals), 4)
                else:
                    row[metric] = None
            row["refusals_n"] = sum(1 for r in recs if r.metrics.get("refusals", 0) > 0)
            table.append(row)
        return table

    def save_summary(self, path: str) -> None:
        """Save summary statistics to JSON."""
        data = {
            "generated_at": datetime.now().isoformat(),
            "total_records": len(self._records),
            "systems": sorted(set(r.system for r in self._records)),
            "categories": sorted(set(r.task_category for r in self._records)),
            "t3": self.export_table_t3(),
            "t4": self.export_table_t4(),
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        logger.info(f"Evaluation summary saved to {path}")
