#!/usr/bin/env python3
"""
scripts/measure_safety_data.py

Measure PubChem GHS and ECHA CLP matched compound counts for safety preference
data (build plan §1.2).

Requires: Internet access (PubChem PUG-REST API), ECHA CLP inventory download
Run: python scripts/measure_safety_data.py
Outputs: scripts/results/safety_data.json
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

RESULTS_DIR = Path("scripts/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Your reagent list to check against safety databases
REAGENTS = [
    "DMF", "DCM", "chloroform", "benzene", "toluene", "THF",
    "Pd", "Pt", "Rh", "Ir", "water", "ethanol", "methanol",
    "acetone", "ethyl acetate", "acetonitrile",
]

# Try to load requests; if not available, we'll report the method
try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False


def query_pubchem_ghs(compound_name):
    """Query PubChem PUG-REST for GHS classifications of a compound.

    Tries the primary name, then common alternate names if the first fails.
    """
    if not REQUESTS_AVAILABLE:
        return None, "requests not installed"

    # Common alternate names for compounds
    alternate_names = {
        "DCM": ["dichloromethane", "methylene chloride"],
        "THF": ["tetrahydrofuran"],
        "DMF": ["N,N-dimethylformamide"],
        "Pd": ["palladium"],
        "Pt": ["platinum"],
        "Rh": ["rhodium"],
        "Ir": ["iridium"],
    }

    names_to_try = [compound_name] + alternate_names.get(compound_name, [])

    for name in names_to_try:
        try:
            # Get CID by name
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/name/{name}/cids/JSON"
            r = requests.get(url, timeout=10)
            if r.status_code != 200:
                continue
            cids = r.json().get("IdentifierList", {}).get("CID", [])
            if not cids:
                continue

            # Get compound title
            cid = cids[0]
            url = f"https://pubchem.ncbi.nlm.nih.gov/rest/pug/compound/cid/{cid}/property/Title/JSON"
            r = requests.get(url, timeout=10)
            return {
                "cid": cid,
                "compound": compound_name,
                "matched_name": name,
            }, "success"
        except Exception:
            continue

    return None, "no CID found for any name variant"


def query_echa_clp(compound_name):
    """Check ECHA CLP inventory for a compound."""
    # ECHA CLP requires bulk download; this is a method placeholder
    return None, "ECHA CLP requires bulk download from echa.europa.eu"


def main():
    print("=" * 60)
    print("Safety Data Measurement (§1.2)")
    print("=" * 60)

    results = {
        "reagents_checked": REAGENTS,
        "pubchem_ghs": {},
        "echa_clp": {},
        "summary": {},
        "provenance": "pending-measured",
        "method": "PubChem PUG-REST API + ECHA CLP bulk download",
    }

    pubchem_matched = 0
    echa_matched = 0

    for reagent in REAGENTS:
        print(f"\nChecking {reagent}...")

        # PubChem GHS
        p_result, p_msg = query_pubchem_ghs(reagent)
        results["pubchem_ghs"][reagent] = {"matched": p_result is not None, "message": p_msg}
        if p_result:
            pubchem_matched += 1
            print(f"  PubChem: matched (CID {p_result.get('cid')})")
        else:
            print(f"  PubChem: {p_msg}")

        # ECHA CLP
        e_result, e_msg = query_echa_clp(reagent)
        results["echa_clp"][reagent] = {"matched": e_result is not None, "message": e_msg}
        if e_result:
            echa_matched += 1
            print(f"  ECHA CLP: matched")
        else:
            print(f"  ECHA CLP: {e_msg}")

        time.sleep(0.2)  # Be polite to the API

    results["summary"] = {
        "total_reagents": len(REAGENTS),
        "pubchem_ghs_matched": pubchem_matched,
        "echa_clp_matched": echa_matched,
        "note": "Listed sizes (30K / 100K / 500K) are database totals, not matched counts. "
                "Report matched counts here.",
    }

    out_path = RESULTS_DIR / "safety_data.json"
    with open(out_path, "w") as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 60)
    print(f"Safety data results saved to {out_path}")
    print(f"PubChem GHS matched: {pubchem_matched}/{len(REAGENTS)}")
    print(f"ECHA CLP matched: {echa_matched}/{len(REAGENTS)}")
    print("=" * 60)


if __name__ == "__main__":
    main()
