# evaluation/contamination.py

"""§3.2 Contamination control.

Checks:
- KG built from pre-2023 sources; evaluation on post-2023 reactions
- Exact-match overlap between test queries and KG
- Near-duplicate overlap (reaction fingerprint Tanimuto >= 0.9)
- Mechanistic test reactions held out before KG construction
"""

import json
import logging
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple
from pathlib import Path
from rdkit import Chem
from rdkit.Chem import AllChem, DataStructs
from rdkit import RDLogger

# Suppress RDKit parse errors/warnings (expected for organometallic reagents in KG)
RDLogger.DisableLog('rdApp.*')
_orig_stderr = sys.stderr
class _DevNull:
    def write(self, *a, **k): pass
    def flush(self, *a, **k): pass

# Optional LSH dependency
try:
    from datasketch import MinHash, MinHashLSH
    _HAS_DATASKETCH = True
except ImportError:
    MinHash = None
    MinHashLSH = None
    _HAS_DATASKETCH = False

logger = logging.getLogger(__name__)


@dataclass
class ContaminationResult:
    """Contamination check result for one test set."""
    test_set: str
    exact_match_overlap: int
    near_duplicates_tanimoto_0_9: int
    training_samples_removed: int
    details: Dict = field(default_factory=dict)

    def to_dict(self) -> Dict:
        return {
            "test_set": self.test_set,
            "exact_match_overlap": self.exact_match_overlap,
            "near_duplicates_tanimoto_0_9": self.near_duplicates_tanimoto_0_9,
            "training_samples_removed": self.training_samples_removed,
            "details": self.details,
        }


# ═════════════════════════════════════════════════════════════════════════════
# Parallel helper functions (module-level for pickling)
# ═════════════════════════════════════════════════════════════════════════════

def _canonicalize_smiles(smiles: str) -> Optional[str]:
    """Canonicalize a reaction SMILES string (worker-safe, module-level)."""
    if not smiles:
        return None
    try:
        parts = smiles.split(">>", 1)
        if len(parts) == 2:
            reactants_str, products_str = parts
        else:
            reactants_str = parts[0]
            products_str = ""

        def canonicalize_side(side_str: str) -> str:
            if not side_str:
                return ""
            molecules = [s.strip() for s in side_str.split(".") if s.strip()]
            canon_molecules = []
            for smi in molecules:
                clean = re.sub(r":\d+", "", smi)
                mol = Chem.MolFromSmiles(clean)
                if mol is not None:
                    canon_molecules.append(Chem.MolToSmiles(mol))
            return ".".join(sorted(canon_molecules))

        canon_reactants = canonicalize_side(reactants_str)
        canon_products = canonicalize_side(products_str)

        if canon_reactants and canon_products:
            return f"{canon_reactants}>>{canon_products}"
        elif canon_reactants:
            return canon_reactants
        elif canon_products:
            return canon_products
        else:
            return None
    except Exception:
        return None


def _canonicalize_batch(smiles_batch: List[str]) -> List[Optional[str]]:
    """Canonicalize a batch of SMILES (worker-safe)."""
    return [_canonicalize_smiles(s) for s in smiles_batch]


def _make_fingerprint(canon: Optional[str]):
    """Make a Morgan fingerprint from a canonical reaction SMILES (reactants side)."""
    if not canon:
        return None
    try:
        fp_side = canon.split(">>", 1)[0] if ">>" in canon else canon
        mol = Chem.MolFromSmiles(fp_side)
        if mol is None:
            return None
        return AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
    except Exception:
        return None


def _make_fingerprint_batch(canons: List[Optional[str]]) -> List:
    """Make fingerprints for a batch of canonical SMILES."""
    return [_make_fingerprint(c) for c in canons]


def _check_query_batch(args: Tuple[List[str], List, int, float]) -> Dict:
    """Check a batch of test queries against KG fingerprints (worker-safe).

    args: (test_queries, kg_fingerprints, kg_count, tanimoto_threshold)
    """
    test_queries, kg_fingerprints, kg_count, threshold = args
    exact_match = 0
    near_duplicates = 0
    matched_queries: List[str] = []
    kg_set = None  # Will be passed separately if needed

    for query in test_queries:
        canon = _canonicalize_smiles(query)
        if not canon:
            continue
        # Near-duplicate: Tanimoto >= threshold against any KG fingerprint
        query_mol = Chem.MolFromSmiles(canon)
        if query_mol:
            query_fp = AllChem.GetMorganFingerprintAsBitVect(query_mol, 2, 2048)
            for kg_fp in kg_fingerprints:
                if kg_fp is None:
                    continue
                sim = DataStructs.TanimotoSimilarity(query_fp, kg_fp)
                if sim >= threshold:
                    near_duplicates += 1
                    matched_queries.append(query)
                    break

    return {
        "near_duplicates": near_duplicates,
        "matched_queries": matched_queries[:10],
    }


class ContaminationChecker:
    """Checks for contamination between training data / KG and evaluation sets."""

    def __init__(self, kg_reaction_smiles: Optional[List[str]] = None,
                 workers: int = None, use_lsh: bool = False):
        """
        Args:
            kg_reaction_smiles: List of reaction SMILES in the KG (for overlap checking).
            workers: Number of worker processes (default: all CPU cores).
            use_lsh: Use LSH (MinHash) index for near-duplicate search instead of
                     brute-force O(N×M) scan. Requires datasketch package.
        """
        self.kg_reactions: Set[str] = set()
        self.kg_fingerprints: List = []
        self.lsh_index: Optional[object] = None
        self.use_lsh = use_lsh
        self.workers = workers or (os.cpu_count() or 8)
        if kg_reaction_smiles:
            self._build_kg_index(kg_reaction_smiles)

    def _build_kg_index(self, reaction_smiles: List[str]) -> None:
        """Build index of KG reactions for overlap checking (parallel)."""
        total = len(reaction_smiles)
        logger.info(f"Canonicalizing {total:,} KG reactions with {self.workers} workers...")

        # Chunk for parallel canonicalization
        chunk = max(1, total // (self.workers * 4) or 1)
        chunks = [reaction_smiles[i:i + chunk]
                  for i in range(0, total, chunk)]

        canon_results: List[Optional[str]] = []
        with ProcessPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(_canonicalize_batch, c): i for i, c in enumerate(chunks)}
            completed = 0
            for fut in as_completed(futs):
                canon_results.extend(fut.result())
                completed += 1
                if completed % 25 == 0 or completed == len(chunks):
                    logger.info(f"  Canonicalized {completed}/{len(chunks)} chunks")

        # Build exact-match set
        valid_canons = [c for c in canon_results if c]
        self.kg_reactions = set(valid_canons)
        logger.info(f"Exact-match set: {len(self.kg_reactions):,} canonical reactions")

        # Build fingerprints in parallel
        logger.info(f"Computing fingerprints for {len(valid_canons):,} reactions...")
        fp_chunks = [valid_canons[i:i + chunk]
                     for i in range(0, len(valid_canons), chunk)]

        with ProcessPoolExecutor(max_workers=self.workers) as ex:
            futs = {ex.submit(_make_fingerprint_batch, c): i for i, c in enumerate(fp_chunks)}
            completed = 0
            for fut in as_completed(futs):
                fps = fut.result()
                for fp in fps:
                    if fp is not None:
                        self.kg_fingerprints.append(fp)
                completed += 1
                if completed % 25 == 0 or completed == len(fp_chunks):
                    logger.info(f"  Fingerprinted {completed}/{len(fp_chunks)} chunks")

        logger.info(f"Built KG index: {len(self.kg_reactions):,} reactions, "
                    f"{len(self.kg_fingerprints):,} fingerprints")

        # Build LSH index if requested
        if self.use_lsh:
            self._build_lsh_index(valid_canons)

    def _build_lsh_index(self, valid_canons: List[str]) -> None:
        """Build a MinHash LSH index over KG reactions for fast near-dup lookup."""
        if not _HAS_DATASKETCH:
            logger.warning("datasketch not installed; cannot build LSH index. "
                           "Install with: pip install datasketch")
            self.use_lsh = False
            return

        logger.info(f"Building MinHash LSH index over {len(valid_canons):,} reactions...")
        import time
        t0 = time.time()

        self.lsh_index = MinHashLSH(threshold=0.9, num_perm=128)

        # Add fingerprints in parallel chunks
        chunk = max(1, len(valid_canons) // (self.workers * 4) or 1)
        canon_chunks = [valid_canons[i:i + chunk]
                        for i in range(0, len(valid_canons), chunk)]

        completed = 0
        for canon in valid_canons:
            mh = MinHash(num_perm=128)
            fp_side = canon.split(">>", 1)[0] if ">>" in canon else canon
            mol = Chem.MolFromSmiles(fp_side)
            if mol is None:
                continue
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
            # Extract set bits as MinHash hash values
            bits = list(fp.GetOnBits())
            for b in bits:
                mh.update(str(b).encode('utf-8'))
            self.lsh_index.insert(f"kg_{completed}", mh)
            completed += 1
            if completed % 100000 == 0 or completed == len(valid_canons):
                logger.info(f"  LSH inserted {completed}/{len(valid_canons)}")

        logger.info(f"LSH index built in {time.time()-t0:.1f}s")

    def check_test_set(
        self,
        test_set_name: str,
        test_queries: List[str],
        training_samples_removed: int = 0,
    ) -> ContaminationResult:
        """Check a test set for contamination with the KG (parallel)."""
        exact_match = 0
        near_duplicates = 0
        matched_query_smiles: List[str] = []

        logger.info(f"Starting contamination check [{test_set_name}] with "
                    f"{len(test_queries):,} test queries, {self.workers} workers")

        # Canonicalize test queries in parallel
        canon_queries: List[Tuple[str, Optional[str]]] = []
        if test_queries:
            total = len(test_queries)
            chunk = max(1, total // (self.workers * 4) or 1)
            chunks = [test_queries[i:i + chunk]
                      for i in range(0, total, chunk)]
            completed = 0
            last_log = __import__("time").time()
            with ProcessPoolExecutor(max_workers=self.workers) as ex:
                futs = {ex.submit(_canonicalize_batch, c): i for i, c in enumerate(chunks)}
                for fut in as_completed(futs):
                    canons = fut.result()
                    idx = futs[fut]
                    for q, c in zip(chunks[idx], canons):
                        canon_queries.append((q, c))
                    completed += 1
                    now = __import__("time").time()
                    if completed % 10 == 0 or completed == len(chunks) or (now - last_log) > 5:
                        pct = completed / len(chunks) * 100
                        logger.info(
                            f"[{test_set_name}] Canonicalizing queries: "
                            f"{completed}/{len(chunks)} chunks ({pct:.1f}%)"
                        )
                        last_log = now

        # Exact match
        exact_match = 0
        for query, canon in canon_queries:
            if canon and canon in self.kg_reactions:
                exact_match += 1
                matched_query_smiles.append(query)
        logger.info(f"[{test_set_name}] Exact matches: {exact_match}")

        # Near-duplicate: LSH or brute-force scan against KG fingerprints
        non_exact = [(q, c) for q, c in canon_queries if c and c not in self.kg_reactions]
        if non_exact:
            query_batch = [q for q, c in non_exact]

            if self.use_lsh and self.lsh_index is not None:
                # LSH-based near-dup search: sub-linear lookup
                logger.info(f"[{test_set_name}] LSH near-dup scan over "
                            f"{len(query_batch)} non-exact queries...")
                for i, query in enumerate(query_batch):
                    canon = None
                    for q, c in canon_queries:
                        if q == query:
                            canon = c
                            break
                    if not canon:
                        continue
                    fp_side = canon.split(">>", 1)[0] if ">>" in canon else canon
                    mol = Chem.MolFromSmiles(fp_side)
                    if mol is None:
                        continue
                    query_fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, 2048)
                    mh = MinHash(num_perm=128)
                    bits = list(query_fp.GetOnBits())
                    for b in bits:
                        mh.update(str(b).encode('utf-8'))
                    matches = self.lsh_index.query(mh)
                    if matches:
                        near_duplicates += 1
                        matched_query_smiles.append(query)
                    if (i + 1) % 10 == 0 or (i + 1) == len(query_batch):
                        logger.info(
                            f"[{test_set_name}] LSH near-dup: "
                            f"{i+1}/{len(query_batch)} queries | "
                            f"near-dup so far: {near_duplicates}"
                        )
            elif self.kg_fingerprints:
                # Brute-force O(N×M) scan (original behavior)
                logger.info(f"[{test_set_name}] Brute-force near-dup scan over "
                            f"{len(query_batch)} non-exact queries × "
                            f"{len(self.kg_fingerprints):,} KG fingerprints...")
                total_q = len(query_batch)
                chunk = max(1, total_q // (self.workers * 2) or 1)
                query_chunks = [query_batch[i:i + chunk]
                                for i in range(0, total_q, chunk)]

                args_list = [(qc, self.kg_fingerprints, len(self.kg_fingerprints), 0.9)
                             for qc in query_chunks]

                completed = 0
                last_log = __import__("time").time()
                with ProcessPoolExecutor(max_workers=self.workers) as ex:
                    futs = {ex.submit(_check_query_batch, a): i for i, a in enumerate(args_list)}
                    for fut in as_completed(futs):
                        result = fut.result()
                        near_duplicates += result["near_duplicates"]
                        matched_query_smiles.extend(result["matched_queries"])
                        completed += 1
                        now = __import__("time").time()
                        if completed % 10 == 0 or completed == len(query_chunks) or (now - last_log) > 5:
                            pct = completed / len(query_chunks) * 100
                            logger.info(
                                f"[{test_set_name}] Near-dup scan: "
                                f"{completed}/{len(query_chunks)} chunks ({pct:.1f}%) | "
                                f"near-dup so far: {near_duplicates}"
                            )
                            last_log = now

        result = ContaminationResult(
            test_set=test_set_name,
            exact_match_overlap=exact_match,
            near_duplicates_tanimoto_0_9=near_duplicates,
            training_samples_removed=training_samples_removed,
            details={
                "matched_query_count": len(matched_query_smiles),
                "matched_queries": matched_query_smiles[:10],
                "kg_reaction_count": len(self.kg_reactions),
                "kg_fingerprint_count": len(self.kg_fingerprints),
                "workers": self.workers,
            },
        )
        logger.info(
            f"Contamination check [{test_set_name}] COMPLETE: "
            f"exact={exact_match}, near-dup(T>=0.9)={near_duplicates}, "
            f"removed={training_samples_removed}"
        )
        return result

    def check_holdout_before_build(
        self,
        holdout_reactions: List[str],
        kg_reactions_before_holdout: List[str],
    ) -> Dict:
        """Verify mechanistic test reactions were held out BEFORE KG construction."""
        holdout_canon = {_canonicalize_smiles(s)
                         for s in holdout_reactions if _canonicalize_smiles(s)}
        kg_canon = {_canonicalize_smiles(s)
                    for s in kg_reactions_before_holdout if _canonicalize_smiles(s)}

        overlap = holdout_canon & kg_canon

        return {
            "holdout_count": len(holdout_canon),
            "kg_count": len(kg_canon),
            "overlap_count": len(overlap),
            "overlap_reactions": list(overlap)[:10],
            "holdout_properly_isolated": len(overlap) == 0,
        }


def generate_t7_table(results: List[ContaminationResult]) -> List[Dict]:
    """Generate T7 contamination table from check results."""
    table = []
    for r in results:
        table.append({
            "test_set": r.test_set,
            "exact_match_overlap_with_KG": r.exact_match_overlap,
            "near_duplicates_tanimoto_ge_0_9": r.near_duplicates_tanimoto_0_9,
            "training_samples_removed": r.training_samples_removed,
        })
    return table
