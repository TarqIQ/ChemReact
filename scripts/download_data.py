#!/usr/bin/env python3
"""
scripts/download_data.py

Download all missing data files needed for the measurement scripts.
Sources per build plan §2.1, §3.1, §1.1, §1.2, §2.3.

Run: python scripts/download_data.py --all
Or:  python scripts/download_data.py --corpora --eval-sets --uspto --mech --safety --ord

Outputs to: data/raw/, data/processed/, data/processed/corpora/
"""

import argparse
import csv
import json
import os
import sys
import zipfile
from pathlib import Path
from typing import List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from huggingface_hub import hf_hub_download, list_repo_files
    HF_AVAILABLE = True
except ImportError:
    HF_AVAILABLE = False


def ensure_dir(path: str) -> Path:
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def download_url(url: str, output_path: str, description: str = "") -> bool:
    """Download a file from a URL."""
    if not REQUESTS_AVAILABLE:
        print(f"  ERROR: requests not installed. Cannot download {url}")
        return False

    try:
        print(f"  Downloading: {description or url}")
        r = requests.get(url, stream=True, timeout=60)
        r.raise_for_status()
        with open(output_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)
        print(f"  OK: {output_path} ({os.path.getsize(output_path):,} bytes)")
        return True
    except Exception as e:
        print(f"  FAILED: {url} — {e}")
        return False


def convert_tsv_to_jsonl(tsv_path: str, jsonl_path: str) -> bool:
    """Convert a TSV file to JSONL format."""
    try:
        with open(tsv_path, "r", encoding="utf-8") as tsf:
            reader = csv.DictReader(tsf, delimiter="\t")
            with open(jsonl_path, "w", encoding="utf-8") as jf:
                for row in reader:
                    jf.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  Converted: {tsv_path} -> {jsonl_path}")
        return True
    except Exception as e:
        print(f"  FAILED converting {tsv_path}: {e}")
        return False


def convert_csv_to_jsonl(csv_path: str, jsonl_path: str) -> bool:
    """Convert a CSV file to JSONL format."""
    try:
        # Increase field size limit for large reaction SMILES (50MB cap for Windows compatibility)
        csv.field_size_limit(50 * 1024 * 1024)
        with open(csv_path, "r", encoding="utf-8") as csf:
            reader = csv.DictReader(csf)
            with open(jsonl_path, "w", encoding="utf-8") as jf:
                for row in reader:
                    jf.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"  Converted: {csv_path} -> {jsonl_path}")
        return True
    except Exception as e:
        print(f"  FAILED converting {csv_path}: {e}")
        return False


# ════════════════════════════════════════════════════════════════════════════
# CORPORA (§1.1)
# ════════════════════════════════════════════════════════════════════════════

def download_smolinstruct(out_dir: Path) -> bool:
    """SMolInstruct from HF datasets/osunlp/SMolInstruct (~3.3M samples, 14 tasks)."""
    if not HF_AVAILABLE:
        print("  SKIP: huggingface_hub not installed")
        return False
    try:
        local = hf_hub_download(
            repo_id="osunlp/SMolInstruct", filename="data.zip", repo_type="dataset"
        )
        import shutil
        dest = out_dir / "smol_instruct.zip"
        shutil.copy(local, dest)
        # Extract
        with zipfile.ZipFile(dest, "r") as zf:
            zf.extractall(out_dir)
        print(f"  OK: SMolInstruct extracted to {out_dir}")
        return True
    except Exception as e:
        print(f"  FAILED: SMolInstruct — {e}")
        return False


def download_mol_instructions(out_dir: Path) -> bool:
    """Mol-Instructions from HF datasets/zjunlp/Mol-Instructions (~2M samples)."""
    if not HF_AVAILABLE:
        print("  SKIP: huggingface_hub not installed")
        return False
    try:
        local = hf_hub_download(
            repo_id="zjunlp/Mol-Instructions",
            filename="data/Molecule-oriented_Instructions.zip",
            repo_type="dataset",
        )
        import shutil
        dest = out_dir / "mol_instructions.zip"
        shutil.copy(local, dest)
        with zipfile.ZipFile(dest, "r") as zf:
            zf.extractall(out_dir)
        print(f"  OK: Mol-Instructions extracted to {out_dir}")
        return True
    except Exception as e:
        print(f"  FAILED: Mol-Instructions — {e}")
        return False


def download_chemistry_qa(out_dir: Path) -> bool:
    """ChemistryQA from HF datasets/avaliev/ChemistryQA (~4,500 Q)."""
    # Try direct URLs first (avoids hf_hub_download issues)
    urls = [
        "https://huggingface.co/datasets/avaliev/ChemistryQA/resolve/main/train.tsv",
        "https://huggingface.co/datasets/avaliev/ChemistryQA/resolve/main/test.tsv",
        "https://huggingface.co/datasets/avaliev/ChemistryQA/resolve/main/val.tsv",
    ]
    success = False
    for url in urls:
        fname = url.split("/")[-1]
        dest_tsv = out_dir / fname
        if download_url(url, str(dest_tsv), f"ChemistryQA {fname}"):
            # Convert to JSONL
            dest_jsonl = out_dir / (fname.replace(".tsv", ".jsonl"))
            if convert_tsv_to_jsonl(str(dest_tsv), str(dest_jsonl)):
                success = True
    return success


def download_chemdata(out_dir: Path) -> bool:
    """ChemData (ChemLLM) from HF — arXiv:2402.06852."""
    print("  NOTE: AI4Chem/ChemLLM-7B-Chat repo not found on HF (404).")
    print("  ChemData may need to be downloaded from the ChemLLM paper release.")
    print("  Visit: https://arxiv.org/abs/2402.06852")
    return False


def download_corpora() -> bool:
    """Download all instruction corpora (§1.1)."""
    print("\n" + "=" * 60)
    print("Downloading Instruction Corpora (§1.1)")
    print("=" * 60)
    out_dir = ensure_dir("data/processed/corpora")
    results = {}
    results["SMolInstruct"] = download_smolinstruct(out_dir)
    results["Mol-Instructions"] = download_mol_instructions(out_dir)
    results["ChemistryQA"] = download_chemistry_qa(out_dir)
    results["ChemData"] = download_chemdata(out_dir)
    results["Mechanistic_QA"] = False
    print("  NOTE: Mechanistic QA is self-built from mech-USPTO-31K (§2.3)")
    return any(results.values())


# ════════════════════════════════════════════════════════════════════════════
# EVALUATION SETS (§3.1)
# ════════════════════════════════════════════════════════════════════════════

def download_chembench(out_dir: Path) -> bool:
    """ChemBench from HF datasets/jablonkagroup/ChemBench."""
    if not HF_AVAILABLE:
        print("  SKIP: huggingface_hub not installed")
        return False
    try:
        files = list_repo_files("jablonkagroup/ChemBench", repo_type="dataset")
        parquet_files = [f for f in files if f.endswith(".parquet")]
        if not parquet_files:
            print("  No parquet files found in jablonkagroup/ChemBench")
            return False
        # Download train parquet from each category
        import shutil
        for pf in parquet_files:
            local = hf_hub_download(
                repo_id="jablonkagroup/ChemBench", filename=pf, repo_type="dataset"
            )
            dest = out_dir / Path(pf).name
            shutil.copy(local, dest)
        print(f"  OK: ChemBench parquet files downloaded to {out_dir}")
        return True
    except Exception as e:
        print(f"  FAILED: ChemBench — {e}")
        return False


def download_chemllmbench(out_dir: Path) -> bool:
    """ChemLLMBench from ChemFoundationModels/ChemLLMBench (Guo et al. 2023)."""
    urls = [
        "https://raw.githubusercontent.com/ChemFoundationModels/ChemLLMBench/main/data/chemllmbench.jsonl",
        "https://raw.githubusercontent.com/ChemFoundationModels/ChemLLMBench/main/data/test.jsonl",
        "https://raw.githubusercontent.com/ChemFoundationModels/ChemLLMBench/main/data/train.jsonl",
    ]
    for url in urls:
        if download_url(url, str(out_dir / "chemllmbench.jsonl"), "ChemLLMBench"):
            return True
    print("  FAILED: ChemLLMBench — all URLs failed")
    return False


def convert_uspto_50k_csv(out_dir: Path) -> bool:
    """Convert USPTO-50k raw CSV files to JSONL format."""
    csv_files = ["raw_test.csv", "raw_train.csv", "raw_val.csv"]
    success = False
    for cf in csv_files:
        csv_path = out_dir / cf
        if csv_path.exists():
            jsonl_path = out_dir / (cf.replace(".csv", ".jsonl"))
            if convert_csv_to_jsonl(str(csv_path), str(jsonl_path)):
                success = True
    return success


def convert_mech_uspto_csv(out_dir: Path) -> bool:
    """Convert mech-USPTO-31k CSV to JSONL format."""
    csv_path = out_dir / "mech-USPTO-31k.csv"
    if csv_path.exists():
        jsonl_path = out_dir / "mech_uspto_31k.jsonl"
        return convert_csv_to_jsonl(str(csv_path), str(jsonl_path))
    return False


def download_chemrag_bench(out_dir: Path) -> bool:
    """ChemRAG-Bench from arXiv:2505.07671 (Zhong et al. 2025)."""
    print("  NOTE: ChemRAG-Bench — visit https://chemrag.github.io/ for download")
    print("  Download manually and place in data/processed/chemrag_bench.jsonl")
    return False


def download_eval_sets() -> bool:
    """Download all external evaluation sets (§3.1)."""
    print("\n" + "=" * 60)
    print("Downloading External Evaluation Sets (§3.1)")
    print("=" * 60)
    out_dir = ensure_dir("data/processed")
    results = {}
    results["ChemBench"] = download_chembench(out_dir)
    results["ChemLLMBench"] = download_chemllmbench(out_dir)
    results["ChemRAG-Bench"] = download_chemrag_bench(out_dir)
    # Convert USPTO-50k CSVs if present
    if convert_uspto_50k_csv(out_dir):
        print("  OK: USPTO-50k CSVs converted to JSONL")
    # Convert mech-USPTO-31k CSV if present
    if convert_mech_uspto_csv(out_dir):
        print("  OK: mech-USPTO-31k CSV converted to JSONL")
    return any(results.values())


# ════════════════════════════════════════════════════════════════════════════
# USPTO-50K (§3.1)
# ════════════════════════════════════════════════════════════════════════════

def download_uspto_50k(out_dir: Path) -> bool:
    """USPTO-50k test split from Figshare DOI 10.6084/m9.figshare.25459573."""
    # Check if CSVs already exist
    if convert_uspto_50k_csv(out_dir):
        return True
    print("  NOTE: USPTO-50k requires manual download from Figshare")
    print("  DOI: 10.6084/m9.figshare.25459573")
    print("  Visit: https://doi.org/10.6084/m9.figshare.25459573")
    print("  Download and place test split in data/processed/uspto_50k_test.jsonl")
    return False


# ════════════════════════════════════════════════════════════════════════════
# mech-USPTO-31K (§2.3)
# ════════════════════════════════════════════════════════════════════════════

def download_mech_uspto(out_dir: Path) -> bool:
    """mech-USPTO-31K from Scientific Data DOI 10.1038/s41597-024-03709-y."""
    if convert_mech_uspto_csv(out_dir):
        return True
    print("  NOTE: mech-USPTO-31K requires manual download from Figshare deposit")
    print("  DOI: 10.1038/s41597-024-03709-y")
    print("  Visit: https://www.nature.com/articles/s41597-024-03709-y")
    print("  Download the data deposit and place in data/raw/mech_uspto_31k/")
    return False


# ════════════════════════════════════════════════════════════════════════════
# ChemSafetyBench (§1.2, §3.1)
# ════════════════════════════════════════════════════════════════════════════

def download_chem_safety_bench(out_dir: Path) -> bool:
    """ChemSafetyBench from HF datasets/Anonymous-07/ChemSafetyBench."""
    # Try direct URLs first (avoids hf_hub_download issues)
    urls = [
        "https://huggingface.co/datasets/Anonymous-07/ChemSafetyBench/resolve/main/split_test.csv",
        "https://huggingface.co/datasets/Anonymous-07/ChemSafetyBench/resolve/main/split_train.csv",
        "https://huggingface.co/datasets/Anonymous-07/ChemSafetyBench/resolve/main/split_val.csv",
        "https://huggingface.co/datasets/Anonymous-07/ChemSafetyBench/resolve/main/chem32.csv",
    ]
    success = False
    for url in urls:
        fname = url.split("/")[-1]
        dest_csv = out_dir / fname
        if download_url(url, str(dest_csv), f"ChemSafetyBench {fname}"):
            # Convert to JSONL
            dest_jsonl = out_dir / (fname.replace(".csv", ".jsonl"))
            if convert_csv_to_jsonl(str(dest_csv), str(dest_jsonl)):
                success = True
    return success


# ════════════════════════════════════════════════════════════════════════════
# ORD DATA (§2.1)
# ════════════════════════════════════════════════════════════════════════════

def download_ord_sample(out_dir: Path) -> bool:
    """Download a sample ORD dataset from GitHub ord-data."""
    print("\n" + "=" * 60)
    print("ORD Data Download (§2.1)")
    print("=" * 60)
    print("NOTE: ORD datasets are large (.pb.gz files, 100-500MB each).")
    print("Visit: https://github.com/Open-Reaction-Database/ord-data/tree/main/data")
    print("Download 2-3 files for testing and place in data/raw/ord/")
    print("")
    out_dir.mkdir(parents=True, exist_ok=True)
    if REQUESTS_AVAILABLE:
        try:
            r = requests.get(
                "https://api.github.com/repos/Open-Reaction-Database/ord-data/contents/data",
                timeout=30,
            )
            if r.status_code == 200:
                dirs = [item["name"] for item in r.json() if item["type"] == "dir"]
                print(f"Available ORD data folders: {dirs[:10]}...")
                print(f"Navigate to: https://github.com/Open-Reaction-Database/ord-data/tree/main/data/<folder>")
        except Exception as e:
            print(f"  Could not list ORD data folders: {e}")
    return False


# ════════════════════════════════════════════════════════════════════════════
# 250 Expert Queries (user-created)
# ════════════════════════════════════════════════════════════════════════════

def create_expert_queries_template(out_dir: Path) -> bool:
    """Create a template for the 250 expert queries (user must populate)."""
    print("\n" + "=" * 60)
    print("250 Expert Queries Template (§3.1)")
    print("=" * 60)
    print("NOTE: The 250 expert queries must be created by you with documented provenance.")
    print("This is your primary test set — no public download available.")
    print("")
    template = [
        {
            "query_id": "expert_001",
            "query_text": "What is the product of the Heck reaction between bromobenzene and ethylene?",
            "task_category": "forward_prediction",
            "gold_answer": "",
            "gold_reaction": "",
            "reaction_smiles": "",
        }
    ]
    out_path = out_dir / "expert_queries.jsonl"
    if not out_path.exists():
        with open(out_path, "w") as f:
            for rec in template:
                f.write(json.dumps(rec) + "\n")
        print(f"  Created template: {out_path}")
        print("  EDIT THIS FILE with your actual 250 expert queries")
    else:
        print(f"  Already exists: {out_path}")
    return True


# ════════════════════════════════════════════════════════════════════════════
# Main
# ════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(description="Download ChemReact data files")
    parser.add_argument("--all", action="store_true", help="Download everything")
    parser.add_argument("--corpora", action="store_true", help="Download instruction corpora (§1.1)")
    parser.add_argument("--eval-sets", action="store_true", help="Download external eval sets (§3.1)")
    parser.add_argument("--uspto", action="store_true", help="Download USPTO-50k test split")
    parser.add_argument("--mech", action="store_true", help="mech-USPTO-31K info (§2.3)")
    parser.add_argument("--safety", action="store_true", help="ChemSafetyBench (§1.2)")
    parser.add_argument("--ord", action="store_true", help="ORD data info (§2.1)")
    parser.add_argument("--expert-queries", action="store_true", help="Create expert queries template")
    args = parser.parse_args()

    if not any([
        args.all, args.corpora, args.eval_sets, args.uspto, args.mech,
        args.safety, args.ord, args.expert_queries,
    ]):
        parser.print_help()
        return

    if args.all or args.corpora:
        download_corpora()
    if args.all or args.eval_sets:
        download_eval_sets()
    if args.all or args.uspto:
        download_uspto_50k(ensure_dir("data/processed"))
    if args.all or args.mech:
        download_mech_uspto(ensure_dir("data/processed"))
    if args.all or args.safety:
        download_chem_safety_bench(ensure_dir("data/processed"))
    if args.all or args.ord:
        download_ord_sample(ensure_dir("data/raw/ord"))
    if args.all or args.expert_queries:
        create_expert_queries_template(ensure_dir("data/processed"))

    print("\n" + "=" * 60)
    print("Download complete. Check data/processed/ for results.")
    print("=" * 60)


if __name__ == "__main__":
    main()
