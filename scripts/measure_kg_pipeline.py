#!/usr/bin/env python3
"""
scripts/measure_kg_pipeline.py

Measure T1 (per-stage pipeline accounting) and T2 (per-source KG statistics)
per build plan §2.6 and §2.1–2.3.

Requires: Neo4j running at bolt://localhost:7687, ORD data in data/processed/ord_data/
Run: python scripts/measure_kg_pipeline.py [--ord-limit N]
Outputs: scripts/results/kg_t1_accounting.json, scripts/results/kg_t2_statistics.json
"""

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s', stream=sys.stdout, force=True)

from pipeline.main import build_chemreact_kg

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description="KG Pipeline Measurement (T1 + T2)")
    parser.add_argument("--ord-limit", type=int, default=10,
                        help="Max ORD reactions to extract (default: 10)")
    args = parser.parse_args()

    print("=" * 60, flush=True)
    print("KG Pipeline Measurement (T1 + T2)", flush=True)
    print("=" * 60, flush=True)

    result = build_chemreact_kg(
        batch_size=args.ord_limit,
        molecules_batch_size=500,
        reactions_batch_size=100,
        accounting_log_path=str(RESULTS_DIR / "kg_t1_accounting.json"),
        statistics_path=str(RESULTS_DIR / "kg_t2_statistics.json"),
    )

    print("\n" + "=" * 60, flush=True)
    print("KG Pipeline Measurement Complete", flush=True)
    print("=" * 60, flush=True)
    print(f"Total reactions: {result['total_reactions']:,}", flush=True)
    print(f"Total molecules: {result['total_molecules']:,}", flush=True)
    print(f"Total templates: {result['total_templates']:,}", flush=True)
    print(f"T1 accounting: {result['accounting_path']}", flush=True)
    print(f"T2 statistics: {result['statistics_path']}", flush=True)

    # Also print T1 table
    from pipeline.kg_accounting import PipelineAccounting
    acct = PipelineAccounting(log_path=str(RESULTS_DIR / "kg_t1_accounting.json"))
    print("\n--- T1 Per-Stage Accounting ---")
    for rec in acct.to_table():
        print(
            f"Stage {rec['stage']} ({rec['stage_name'][:45]:45s}): "
            f"in={rec['input_count']:,}, out={rec['output_count']:,}, "
            f"lost={rec['lost']:,} ({rec['loss_rate']:.1%})",
            flush=True,
        )

    # Print T2 table
    from pipeline.kg_statistics import SourceStatistics
    stats = SourceStatistics()
    # Note: T2 is populated during pipeline run; reload from saved file
    import json as _json
    with open(str(RESULTS_DIR / "kg_t2_statistics.json")) as f:
        t2 = _json.load(f)
    print("\n--- T2 Per-Source Statistics ---")
    for src in t2["sources"]:
        print(
            f"{src['source'][:35]:35s}: "
            f"rxn={src['reactions']:,}, mol={src['molecule_nodes']:,}, "
            f"mech={src['mechanism_step_nodes']:,}, edges={src['edges']:,}"
        )
    print(f"{'TOTAL':35s}: rxn={t2['totals']['reactions']:,}, "
          f"mol={t2['totals']['molecule_nodes']:,}, "
          f"mech={t2['totals']['mechanism_step_nodes']:,}, "
          f"edges={t2['totals']['edges']:,}")


if __name__ == "__main__":
    main()
