#!/usr/bin/env python3
"""
scripts/create_train_data.py

Create train.jsonl from downloaded corpora for training measurement.
Combines SMolInstruct, Mol-Instructions, ChemistryQA into a single JSONL file.

Run: python scripts/create_train_data.py
Output: data/processed/train.jsonl
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

CORPORA_DIR = Path("data/processed/corpora")
OUTPUT_PATH = Path("data/processed/train.jsonl")

# Files to combine (in priority order)
SOURCE_FILES = [
    CORPORA_DIR / "train.jsonl",   # ChemistryQA train
    CORPORA_DIR / "test.jsonl",    # ChemistryQA test  
    CORPORA_DIR / "val.jsonl",     # ChemistryQA val
]

def create_train_data(max_samples=50000):
    """Create combined train.jsonl from corpora."""
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    
    total_written = 0
    seen = set()
    
    with open(OUTPUT_PATH, "w", encoding="utf-8") as out:
        for src in SOURCE_FILES:
            if not src.exists():
                print(f"  SKIP: {src} not found")
                continue
            
            print(f"  Reading: {src}")
            count = 0
            with open(src, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    
                    # Deduplicate by text content
                    text = rec.get("text", rec.get("question", rec.get("instruction", "")))
                    if not text or text in seen:
                        continue
                    seen.add(text)
                    
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    count += 1
                    total_written += 1
                    
                    if max_samples and total_written >= max_samples:
                        break
            
            print(f"  Wrote {count} records from {src}")
            
            if max_samples and total_written >= max_samples:
                break
    
    print(f"\nTotal: {total_written} records written to {OUTPUT_PATH}")
    return total_written


if __name__ == "__main__":
    create_train_data()
