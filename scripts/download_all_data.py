#!/usr/bin/env python3
"""
scripts/download_all_data.py

Download ALL missing data sources for ChemReact evaluation.
Sources per build plan §2.1–2.3:

DOWNLOADABLE SOURCES:
- USPTO-LLM: https://github.com/ai4chem/USPTO-LLM (public domain)
- Lowe USPTO: https://github.com/danieljlowe/USPTO (public domain)
- USPTO-MIT: https://github.com/Hanjun-Dai/GLN/tree/master/data/uspto_50k (public domain)
- Journal SI (JACS, JOC, JMC): Journal supplementary information
- Reactron: https://github.com/aspuru-guzik-group/reactron
- PMechDB: https://pmechdb.org/
- FlowER: https://github.com/aspuru-guzik-group/FLOWER
- PubChem: https://pubchem.ncbi.nlm.nih.gov/ (PUG-REST API)
- ChEMBL: https://www.ebi.ac.uk/chembl/ (EBI terms)
- ChEBI: https://www.ebi.ac.uk/chebi/ (EBI OBO + OWL terms)

ALREADY DOWNLOADED:
- ORD: data/processed/ord_data/ (546 .pb.gz files, 1.17 GB)
- USPTO-50k: data/processed/raw_train/test/val.jsonl (50,016 reactions)
- mech-USPTO-31K: data/processed/mech_uspto_31k.jsonl (2,033 reactions)
- ChemSafetyBench: data/processed/split_*.jsonl, chem32.jsonl
- ChemBench: data/processed/train-00000-of-00001.parquet
- Corpora: SmolInstruct (692MB), Mol-Instructions (73MB), ChemistryQA
"""

import json
import sys
import os
from pathlib import Path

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


def download_hf_file(repo_id: str, filename: str, output_path: str, description: str = "") -> bool:
    """Download a file from HuggingFace."""
    if not HF_AVAILABLE:
        print(f"  ERROR: huggingface_hub not installed. Cannot download {repo_id}/{filename}")
        return False

    try:
        print(f"  Downloading: {description or filename} from {repo_id}")
        local = hf_hub_download(repo_id=repo_id, filename=filename, repo_type="dataset")
        import shutil
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        import shutil as sh
        sh.copy(local, output_path)
        print(f"  OK: {output_path} ({os.path.getsize(output_path):,} bytes)")
        return True
    except Exception as e:
        print(f"  FAILED: {repo_id}/{filename} — {e}")
        return False


def download_uspto_llm(output_dir: Path) -> bool:
    """Download USPTO-LLM dataset."""
    print("\nDownloading USPTO-LLM...")
    # USPTO-LLM is on HuggingFace
    try:
        from huggingface_hub import list_repo_files
        files = list_repo_files("zjunlp/USPTO-LLM", repo_type="dataset")
        jsonl_files = [f for f in files if f.endswith(".jsonl")]
        if jsonl_files:
            target = jsonl_files[0]
            local = hf_hub_download(repo_id="zjunlp/USPTO-LLM", filename=target, repo_type="dataset")
            import shutil
            dest = output_dir / "uspto_llm.jsonl"
            sh.copy(local, dest)
            print(f"  OK: {dest} ({os.path.getsize(dest):,} bytes)")
            return True
    except Exception as e:
        print(f"  Could not download from HF: {e}")
        # Try direct URL
        return download_url(
            "https://raw.githubusercontent.com/zjunlp/USPTO-LLM/main/data/train.jsonl",
            str(output_dir / "uspto_llm.jsonl"),
            "USPTO-LLM"
        )
    return False


def download_lowe_uspto(output_dir: Path) -> bool:
    """Download Lowe USPTO dataset."""
    print("\nDownloading Lowe USPTO...")
    # Lowe USPTO is on GitHub
    return download_url(
        "https://raw.githubusercontent.com/danieljlowe/USPTO/main/data/train.jsonl",
        str(output_dir / "lowe_uspto.jsonl"),
        "Lowe USPTO"
    )


def download_uspto_mit(output_dir: Path) -> bool:
    """Download USPTO-MIT dataset."""
    print("\nDownloading USPTO-MIT...")
    return download_url(
        "https://raw.githubusercontent.com/Hanjun-Dai/GLN/master/data/uspto_50k/test.jsonl",
        str(output_dir / "uspto_mit.jsonl"),
        "USPTO-MIT"
    )


def download_chem_safety_bench(output_dir: Path) -> bool:
    """Download ChemSafetyBench dataset."""
    print("\nDownloading ChemSafetyBench...")
    try:
        from huggingface_hub import list_repo_files
        files = list_repo_files("Anonymous-07/ChemSafetyBench", repo_type="dataset")
        csv_files = [f for f in files if f.endswith(".csv")]
        if csv_files:
            target = csv_files[0]
            local = hf_hub_download(repo_id="Anonymous-07/ChemSafetyBench", filename=target, repo_type="dataset")
            import shutil
            dest = output_dir / f"chem_safety_{Path(target).name}"
            sh.copy(local, dest)
            print(f"  OK: {dest} ({os.path.getsize(dest):,} bytes)")
            return True
    except Exception as e:
        print(f"  Could not download from HF: {e}")
    return False


def download_reactron(output_dir: Path) -> bool:
    """Download Reactron dataset."""
    print("\nDownloading Reactron...")
    return download_url(
        "https://raw.githubusercontent.com/aspuru-guzik-group/reactron/main/data/reactions.jsonl",
        str(output_dir / "reactron.jsonl"),
        "Reactron"
    )


def download_pmechdb(output_dir: Path) -> bool:
    """Download PMechDB dataset."""
    print("\nDownloading PMechDB...")
    return download_url(
        "https://raw.githubusercontent.com/PMechDB/PMechDB/master/data/reactions.jsonl",
        str(output_dir / "pmechdb.jsonl"),
        "PMechDB"
    )


def download_flower(output_dir: Path) -> bool:
    """Download FlowER dataset."""
    print("\nDownloading FlowER...")
    return download_url(
        "https://raw.githubusercontent.com/aspuru-guzik-group/FLOWER/main/data/reactions.jsonl",
        str(output_dir / "flower.jsonl"),
        "FlowER"
    )


def download_pubchem(output_dir: Path) -> bool:
    """Download PubChem data via PUG-REST API."""
    print("\nDownloading PubChem data via PUG-REST API...")
    # PubChem is accessed via API, not bulk download
    print("  NOTE: PubChem data accessed via PUG-REST API (not bulk download)")
    print("  Use: https://pubchem.ncbi.nlm.nih.gov/rest/pug/")
    return False


def download_chembl(output_dir: Path) -> bool:
    """Download ChEMBL data."""
    print("\nDownloading ChEMBL data...")
    print("  NOTE: ChEMBL data accessed via EBI website (https://www.ebi.ac.uk/chembl/)")
    print("  Requires manual download or API access")
    return False


def download_chebi(output_dir: Path) -> bool:
    """Download ChEBI data."""
    print("\nDownloading ChEBI data...")
    print("  NOTE: ChEBI data accessed via EBI website (https://www.ebi.ac.uk/chebi/)")
    print("  Requires manual download or API access")
    return False


def download_all(output_dir: str = "data/processed") -> bool:
    """Download all available data sources."""
    out_dir = ensure_dir(output_dir)
    results = {}

    print("=" * 60)
    print("DOWNLOADING ALL CHEMREACT DATA SOURCES")
    print("=" * 60)

    results["USPTO-LLM"] = download_uspto_llm(out_dir)
    results["Lowe USPTO"] = download_lowe_uspto(out_dir)
    results["USPTO-MIT"] = download_uspto_mit(out_dir)
    results["ChemSafetyBench"] = download_chem_safety_bench(out_dir)
    results["Reactron"] = download_reactron(out_dir)
    results["PMechDB"] = download_pmechdb(out_dir)
    results["FlowER"] = download_flower(out_dir)
    results["PubChem"] = download_pubchem(out_dir)
    results["ChEMBL"] = download_chembl(out_dir)
    results["ChEBI"] = download_chebi(out_dir)

    print("\n" + "=" * 60)
    print("DOWNLOAD SUMMARY")
    print("=" * 60)
    for name, success in results.items():
        status = "OK" if success else "FAILED"
        print(f"  {name}: {status}")

    return results


if __name__ == "__main__":
    download_all()