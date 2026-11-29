# scripts/

Measurement scripts for ChemReact build-plan verification (provenance: pending-measured).

## Overview

These scripts measure the 26 pending items from `VERIFIED_RESEARCH_RESULTS.md` and the
`Plan vs Results.csv` audit. Run them in order — raw results are saved to
`scripts/results/`, then analysed and reformatted into the final results document.

## Scripts

| Script | What it measures | Build plan ref | Resources needed |
|--------|-----------------|----------------|------------------|
| `measure_simple.py` | LoRA params, adapter size, 4-bit footprint, corpus/safety sums, KG node sums, hold-out max, pp vs % corrections | §1.3, §2.1–2.3, §3.7 | None (pure computation) |
| `measure_dedup_corpus.py` | Corpus samples after dedup vs evaluation queries | §1.1, §3.2 | Corpus files, eval sets |
| `measure_safety_data.py` | PubChem GHS / ECHA CLP matched compound counts | §1.2 | Internet access, reagent list |
| `measure_kg_pipeline.py` | T1 per-stage accounting + T2 per-source KG statistics | §2.6, §2.1–2.3 | Neo4j, ORD data |
| `measure_memory_training.py` | Peak GPU memory + training time per seed (3 seeds) | §1.3 | GPU, HF access to Llama-3.1-8B |
| `measure_contamination.py` | T7 contamination: exact-match + Tanimoto ≥ 0.9 overlap | §3.2 | KG reactions, test sets |
| `measure_evaluation.py` | T3 baselines, T4 §3.5 metrics, T5 per-task, ablations | §3.1–3.5, §4 | Trained models, all test sets |
| `measure_mechanism_uspto.py` | USPTO-50k top-k, mech-USPTO-31K hold-out step-wise match | §3.1, §3.5 | USPTO-50k, mech hold-out |

## Usage

```bash
# Quick measurements (no heavy resources)
python scripts/run_all_measurements.py --stage quick

# Extended measurements (need Neo4j, GPU, HF access, test data)
python scripts/run_all_measurements.py --stage extended

# Run a single script
python scripts/measure_simple.py
python scripts/measure_kg_pipeline.py
```

## Results

Raw outputs go to `scripts/results/`:
- `simple_measurements.json`
- `corpus_dedup.json`
- `safety_data.json`
- `kg_t1_accounting.json`, `kg_t2_statistics.json`
- `training_seed{seed}.json`, `training_summary.json`
- `t7_contamination.json`
- `evaluation.jsonl`, `t3_table.json`, `t4_table.json`, `t5_table.json`
- `uspto_50k_topk_template.json`, `mechanism_holdout_template.json`

## Analysis workflow

1. Run scripts → raw results in `scripts/results/`
2. Analyse raw results → update `VERIFIED_RESEARCH_RESULTS.md` tables T1–T7
3. Replace `pending-measured` with actual values (mean ± SD where applicable)
4. Regenerate paper tables from JSONL harness by script (never by hand)

## Notes

- No value is asserted until it traces to a run log or exact computation.
- Scripts that need external resources (Neo4j, GPU, HF access, internet) will
  gracefully skip or produce templates when those resources are unavailable.
- Replace `MockBaseline` in `measure_evaluation.py` with real system calls
  before running the full evaluation.
