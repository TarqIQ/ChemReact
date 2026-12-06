# pipeline/01_data_extraction.py

import json
import logging
from pathlib import Path
import hashlib
import pandas as pd

from rdkit import Chem
from rdkit import RDLogger

logger = logging.getLogger(__name__)

def in_holdout(key: str, frac: float = 0.10, seed: int = 20261207) -> bool:
    """Deterministic hash split. Stable across runs and file reordering:
    the same reaction always lands on the same side, so a rebuild cannot
    silently leak a held-out reaction into the graph.
    """
    digest = hashlib.sha256(f"{seed}:{key}".encode()).hexdigest()
    return int(digest[:8], 16) / 0xFFFFFFFF < frac

def canonical_reaction_key(reaction_smiles):
    """Map-free, order-independent canonical key for reaction matching.

    Both sides of a join MUST go through this same function, or mapped and
    unmapped strings will never match.
    """
    if not isinstance(reaction_smiles, str) or ">" not in reaction_smiles:
        return None
    parts = reaction_smiles.split(">")

    def side(text):
        frags = []
        for frag in text.split("."):
            if not frag:
                continue
            mol = Chem.MolFromSmiles(frag)
            if mol is None:
                return None
            for atom in mol.GetAtoms():
                atom.SetAtomMapNum(0)
            frags.append(Chem.MolToSmiles(mol))
        return ".".join(sorted(frags)) if frags else None

    left, right = side(parts[0]), side(parts[-1])
    return f"{left}>>{right}" if left and right else None

class DataExtractor:
    """Extract and clean chemical reaction data from multiple sources"""
    
    def __init__(self):
        # Load ORD parsing utilities lazily
        try:
            from ord_schema import message_helpers
            from ord_schema.proto import dataset_pb2
            from google.protobuf.json_format import MessageToJson
            self._message_helpers = message_helpers
            self._dataset_pb2 = dataset_pb2
            self._message_to_json = MessageToJson
            self.ord_available = True
        except ImportError:
            logger.warning("ord-schema not installed. ORD extraction will be skipped.")
            self.ord_available = False
        
        # Track extraction progress
        self._ord_file_index = 0
        self._ord_reaction_offset = 0
        
    def extract_from_ord(self, limit=None, ord_dir: str = "data/processed/ord_data"):
        """Extract reactions from local ORD .pb/.pb.gz files"""
        if not self.ord_available:
            logger.warning("ORD utilities unavailable; skipping ORD extraction")
            return pd.DataFrame()

        ord_path = Path(ord_dir)
        if not ord_path.exists():
            logger.warning(f"ORD data directory not found: {ord_path}")
            return pd.DataFrame()

        pb_files = sorted(list(ord_path.rglob("*.pb")) + list(ord_path.rglob("*.pb.gz")))
        if not pb_files:
            logger.warning(f"No ORD .pb/.pb.gz files found in {ord_path}")
            return pd.DataFrame()

        from ord_schema import message_helpers
        from ord_schema.proto import dataset_pb2
        from google.protobuf.json_format import MessageToJson

        import json as _json

        reactions = []
        loaded = 0

        for pb_file in pb_files:
            if limit and loaded >= limit:
                break

            try:
                logger.debug(f"Loading {pb_file.name}...")
                dataset = message_helpers.load_message(str(pb_file), dataset_pb2.Dataset)

                for reaction in dataset.reactions:
                    if limit and loaded >= limit:
                        break

                    try:
                        parsed = self._parse_ord_reaction(reaction)
                        if parsed:
                            reactions.append(parsed)
                            loaded += 1
                    except Exception as e:
                        logger.debug(f"Error parsing reaction: {e}")
                        continue

                logger.info(f"Loaded reactions from {pb_file.name}")

            except Exception as e:
                logger.warning(f"Error loading {pb_file.name}: {e}")
                continue

        return pd.DataFrame(reactions)

    def extract_from_uspto_50k(self, data_dir: str = "data/processed",
                            include_test: bool = False):
        """Extract reactions from USPTO-50k JSONL files.

        raw_test.jsonl is EXCLUDED by default: it is the retrosynthesis test
        split, and loading it into the KG makes any evaluation on it, and any
        contamination check against it, meaningless.
        """
        data_path = Path(data_dir)
        files = ["raw_train.jsonl", "raw_val.jsonl"]
        if include_test:
            files.append("raw_test.jsonl")
            logger.warning(
                "USPTO-50k TEST SPLIT is being loaded into the KG. "
                "Evaluation on USPTO-50k test is contaminated."
            )
        reactions = []

        for fname in files:
            fpath = data_path / fname
            if not fpath.exists():
                logger.warning(f"USPTO-50k file not found: {fpath}")
                continue

            try:
                with open(fpath, encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        rxn_str = rec.get("reactants>reagents>production", "")
                        if not rxn_str or ">>" not in rxn_str:
                            continue

                        reaction_id = rec.get("id", f"uspto50k_{fname}_{line_num}")
                        reaction_class = rec.get("class", "UNK")

                        parts = rxn_str.split(">>", 1)
                        reactants_str = parts[0]
                        products_str = parts[1]

                        reactants = [r.strip() for r in reactants_str.split(".") if r.strip()]
                        products = [p.strip() for p in products_str.split(".") if p.strip()]

                        reactions.append({
                            "reaction_id": reaction_id,
                            "reaction_smiles": rxn_str,
                            "reactants": reactants,
                            "products": products,
                            "solvents": [],
                            "catalysts": [],
                            "reagents": [],
                            "conditions": {},
                            "yield_value": None,
                            "greenness_score": None,
                            "mechanism": None,
                            "source": "USPTO-50k",
                            "reaction_class": reaction_class,
                            "template_id": None,
                        })
            except Exception as e:
                logger.error(f"Error reading {fpath}: {e}")
                continue

        logger.info(f"Extracted {len(reactions)} reactions from USPTO-50k")
        return pd.DataFrame(reactions)

    def extract_from_mech_uspto_31k(self, data_dir: str = "data/processed",
                                holdout_path: str = "data/processed/mech_uspto_31k_holdout.jsonl"):
        """Extract reactions from mech-USPTO-31K JSONL"""
        fpath = Path(data_dir) / "mech_uspto_31k.jsonl"
        if not fpath.exists():
            logger.warning(f"mech-USPTO-31K file not found: {fpath}")
            return pd.DataFrame()

        reactions = []
        try:
            with open(fpath, encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue

                    original = rec.get("original_reactions", "")
                    updated = rec.get("updated_reaction", "")
                    mech_class = rec.get("mechanistic_class", "unknown")
                    mech_steps = rec.get("mechanistic_label", "")
                    data_source = rec.get("data_source", "")

                    rxn_str = updated or original
                    if not rxn_str or ">>" not in rxn_str:
                        continue

                    reaction_id = rec.get("data_source", f"mech_uspto_31k_{line_num}")

                    parts = rxn_str.split(">>", 1)
                    reactants_str = parts[0]
                    products_str = parts[1]

                    reactants = [r.strip() for r in reactants_str.split(".") if r.strip()]
                    products = [p.strip() for p in products_str.split(".") if p.strip()]

                    reactions.append({
                        "reaction_id": reaction_id,
                        "reaction_smiles": rxn_str,
                        "reactants": reactants,
                        "products": products,
                        "solvents": [],
                        "catalysts": [],
                        "reagents": [],
                        "conditions": {},
                        "yield_value": None,
                        "greenness_score": None,
                        "mechanism": mech_class,
                        "source": "mech-USPTO-31K",
                        "reaction_class": mech_class,
                        "template_id": None,
                        "mechanistic_steps": mech_steps,
                        "original_reactions": original,
                        "data_source_url": data_source,
                    })
        except Exception as e:
            logger.error(f"Error reading {fpath}: {e}")

        logger.info(f"Extracted {len(reactions)} reactions from mech-USPTO-31K")

        held_smiles = set()
        hp = Path(holdout_path) if holdout_path else None
        if hp and hp.exists():
            with hp.open(encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rxn = rec.get("reaction_smiles") or rec.get("updated_reaction") \
                        or rec.get("original_reactions")
                    if rxn:
                        held_smiles.add(rxn)
        else:
            logger.warning(
                "No hold-out file at %s -- every mechanism reaction will enter the "
                "KG and there will be no mechanism test set. Run "
                "scripts/make_holdout.py first.", holdout_path,
            )

        kept = [r for r in reactions if r["reaction_smiles"] not in held_smiles]

        logger.info(
            "mech-USPTO-31K: %d parsed, %d loaded, %d excluded by hold-out file",
            len(reactions), len(kept), len(reactions) - len(kept),
        )
        return pd.DataFrame(kept)
        # return pd.DataFrame(reactions)

    def extract_from_chem_safety_bench(self, data_dir: str = "data/processed"):
        """Extract reactions from ChemSafetyBench JSONL files"""
        data_path = Path(data_dir)
        files = ["split_train.jsonl", "split_test.jsonl", "split_val.jsonl", "chem32.jsonl"]
        reactions = []

        for fname in files:
            fpath = data_path / fname
            if not fpath.exists():
                logger.warning(f"ChemSafetyBench file not found: {fpath}")
                continue

            try:
                with open(fpath, encoding="utf-8") as f:
                    for line_num, line in enumerate(f, 1):
                        line = line.strip()
                        if not line:
                            continue
                        try:
                            rec = json.loads(line)
                        except json.JSONDecodeError:
                            continue

                        rxn_str = rec.get("reaction_smiles") or rec.get("reaction", "")
                        if not rxn_str or ">>" not in rxn_str:
                            continue

                        reaction_id = rec.get("reaction_id", f"chem_safety_{fname}_{line_num}")
                        reaction_class = rec.get("reaction_class", "UNK")

                        parts = rxn_str.split(">>", 1)
                        reactants_str = parts[0]
                        products_str = parts[1]

                        reactants = [r.strip() for r in reactants_str.split(".") if r.strip()]
                        products = [p.strip() for p in products_str.split(".") if p.strip()]

                        reactions.append({
                            "reaction_id": reaction_id,
                            "reaction_smiles": rxn_str,
                            "reactants": reactants,
                            "products": products,
                            "solvents": [],
                            "catalysts": [],
                            "reagents": [],
                            "conditions": rec.get("conditions", {}),
                            "yield_value": rec.get("yield"),
                            "greenness_score": rec.get("greenness_score"),
                            "mechanism": rec.get("mechanism"),
                            "source": "ChemSafetyBench",
                            "reaction_class": reaction_class,
                            "template_id": None,
                        })
            except Exception as e:
                logger.error(f"Error reading {fpath}: {e}")
                continue

        logger.info(f"Extracted {len(reactions)} reactions from ChemSafetyBench")
        return pd.DataFrame(reactions)

    def extract_from_chembench(self, data_dir: str = "data/processed"):
        """Extract reactions from ChemBench parquet"""
        fpath = Path(data_dir) / "train-00000-of-00001.parquet"
        if not fpath.exists():
            logger.warning(f"ChemBench file not found: {fpath}")
            return pd.DataFrame()

        try:
            import pyarrow.parquet as pq
            table = pq.read_table(fpath)
            df = table.to_pandas()
        except ImportError:
            logger.warning("pyarrow not installed, cannot read ChemBench parquet")
            return pd.DataFrame()
        except Exception as e:
            logger.error(f"Error reading ChemBench parquet: {e}")
            return pd.DataFrame()

        reactions = []
        for idx, row in df.iterrows():
            rxn_str = row.get("reaction_smiles") or row.get("reaction", "")
            if not rxn_str or ">>" not in rxn_str:
                continue

            reaction_id = row.get("reaction_id", f"chembench_{idx}")
            reaction_class = row.get("reaction_class", "UNK")

            parts = rxn_str.split(">>", 1)
            reactants_str = parts[0]
            products_str = parts[1]

            reactants = [r.strip() for r in reactants_str.split(".") if r.strip()]
            products = [p.strip() for p in products_str.split(".") if p.strip()]

            reactions.append({
                "reaction_id": reaction_id,
                "reaction_smiles": rxn_str,
                "reactants": reactants,
                "products": products,
                "solvents": [],
                "catalysts": [],
                "reagents": [],
                "conditions": {},
                "yield_value": row.get("yield"),
                "greenness_score": row.get("greenness_score"),
                "mechanism": None,
                "source": "ChemBench",
                "reaction_class": reaction_class,
                "template_id": None,
            })

        logger.info(f"Extracted {len(reactions)} reactions from ChemBench")
        return pd.DataFrame(reactions)

    def extract_from_rxno(self):
        """Extract named reactions from RXNO ontology"""
        try:
            from rdflib import Graph

            rxno_path = Path(__file__).resolve().parent / "data" / "rxno.owl"
            if not rxno_path.exists():
                logger.warning("RXNO data file not found, skipping RXNO extraction")
                return pd.DataFrame()

            g = Graph()
            g.parse(rxno_path)

            named_reactions = []
            # TODO: add SPARQL extraction when needed

            return pd.DataFrame(named_reactions)
        except Exception as e:
            logger.warning(f"RXNO extraction failed: {e}")
            return pd.DataFrame()
    
    def extract_from_chemspider(self):
        """Extract reaction procedures from ChemSpider"""
        try:
            # Web scraping implementation
            # Use cssp.chemspider.com API
            print("Warning: ChemSpider extraction not implemented")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error extracting from ChemSpider: {e}")
            return pd.DataFrame()
    
    def extract_from_organic_syntheses(self):
        """Extract curated procedures from Organic Syntheses"""
        try:
            # Scrape orgsyn.org
            # Parse structured procedures
            print("Warning: Organic Syntheses extraction not implemented")
            return pd.DataFrame()
        except Exception as e:
            print(f"Error extracting from Organic Syntheses: {e}")
            return pd.DataFrame()
    
    def extract_from_uspto_mit(self, data_dir: str = "data/processed"):
        """Extract reactions from USPTO-MIT JSONL (not present locally; returns empty)."""
        fpath = Path(data_dir) / "uspto_mit.jsonl"
        if not fpath.exists():
            logger.warning(f"USPTO-MIT file not found: {fpath}")
            return pd.DataFrame()
        reactions = []
        try:
            with open(fpath, encoding="utf-8") as f:
                for line_num, line in enumerate(f, 1):
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rec = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    rxn_str = rec.get("reaction_smiles") or rec.get("reaction", "")
                    if not rxn_str or ">>" not in rxn_str:
                        continue
                    parts = rxn_str.split(">>", 1)
                    reactants = [r.strip() for r in parts[0].split(".") if r.strip()]
                    products = [p.strip() for p in parts[1].split(".") if p.strip()]
                    reactions.append({
                        "reaction_id": rec.get("reaction_id", f"uspto_mit_{line_num}"),
                        "reaction_smiles": rxn_str,
                        "reactants": reactants,
                        "products": products,
                        "solvents": [],
                        "catalysts": [],
                        "reagents": [],
                        "conditions": {},
                        "yield_value": None,
                        "greenness_score": None,
                        "mechanism": None,
                        "source": "USPTO-MIT",
                        "reaction_class": "UNK",
                        "template_id": None,
                    })
        except Exception as e:
            logger.error(f"Error reading {fpath}: {e}")
        logger.info(f"Extracted {len(reactions)} reactions from USPTO-MIT")
        return pd.DataFrame(reactions)

    def extract_from_pmechdb(self, data_dir: str = "data/processed"):
        """Extract mechanism steps from PMechDB parquet files (§2.1–2.3).

        Each PMechDB row is one elementary mechanism step. Reaction SMILES live
        in ``mech_smi_min`` (may carry an atom-mapping ``|...|`` suffix that is
        stripped before parsing). Reactions are grouped by ``rxn_idx``.
        """
        data_path = Path(data_dir)
        files = [
            "pmechdb_train-00000-of-00001.parquet",
            "pmechdb_val-00000-of-00001.parquet",
            "pmechdb_test-00000-of-00001.parquet",
        ]
        try:
            import pyarrow.parquet as pq
        except ImportError:
            logger.warning("pyarrow not installed, cannot read PMechDB parquet")
            return pd.DataFrame()

        reactions = []
        for fname in files:
            fpath = data_path / fname
            if not fpath.exists():
                logger.warning(f"PMechDB file not found: {fpath}")
                continue
            try:
                table = pq.read_table(fpath)
                df = table.to_pandas()
            except Exception as e:
                logger.error(f"Error reading {fpath}: {e}")
                continue

            for _, row in df.iterrows():
                reactants_str = row.get("elem_reac_equ") or ""
                products_str = row.get("elem_prod_equ") or ""
                if not reactants_str or not products_str:
                    continue
                smi = f"{reactants_str}>>{products_str}"
                reactants = [r.strip() for r in reactants_str.split(".") if r.strip()]
                products = [p.strip() for p in products_str.split(".") if p.strip()]
                if not reactants or not products:
                    continue

                rxn_idx = row.get("rxn_idx")
                reaction_id = f"pmechdb_{row.get('source_db','')}_{rxn_idx}_{row.get('step_idx_forward','')}"

                reactions.append({
                    "reaction_id": reaction_id,
                    "reaction_smiles": smi,
                    "reactants": reactants,
                    "products": products,
                    "solvents": [],
                    "catalysts": [],
                    "reagents": [],
                    "conditions": {},
                    "yield_value": None,
                    "greenness_score": None,
                    "mechanism": row.get("mechanistic_class") if "mechanistic_class" in row else None,
                    "source": "PMechDB",
                    "reaction_class": row.get("source_db", "PMechDB"),
                    "template_id": None,
                    "mechanistic_step": True,
                    "step_idx": row.get("step_idx_forward"),
                    "rxn_idx": rxn_idx,
                    "rxn_length": row.get("rxn_length"),
                })

        logger.info(f"Extracted {len(reactions)} mechanism steps from PMechDB")
        return pd.DataFrame(reactions)

    def extract_from_literature(self, pdf_paths):
        """Extract reactions from literature PDFs using ds4sd"""
        # Use ds4sd (Deep Search) for PDF-to-JSON conversion
        # Then parse reactions from SI
        from ds4sd import DeepSearch
        
        ds = DeepSearch()
        extracted_data = []
        
        for pdf_path in pdf_paths:
            # Convert PDF to structured JSON
            json_output = ds.convert_pdf(pdf_path)
            
            # Extract reactions using CEAR (Chemical Entity Recognition)
            reactions = self._extract_reactions_from_json(json_output)
            extracted_data.extend(reactions)
            
        return pd.DataFrame(extracted_data)
    
    def _parse_ord_reaction(self, reaction, reaction_id=None):
        """Parse a single ORD reaction protobuf into dict with rich metadata"""
        try:
            rxn_json = json.loads(
                self._message_to_json(
                    message=reaction,
                )
            )

            # Use provided reaction_id if available (from parquet), otherwise extract from JSON
            if reaction_id:
                rxn_json["reaction_id"] = reaction_id
            else:
                reaction_id = rxn_json.get("reactionId", f"ord_{hash(str(reaction))}")

            # Extract reaction name and type from identifiers
            reaction_name = None
            reaction_type = None
            for identifier in rxn_json.get("identifiers", []):
                if identifier.get("type") == "REACTION_TYPE":
                    reaction_type = identifier.get("value")
                    if not reaction_name:
                        reaction_name = reaction_type
                elif identifier.get("type") == "CUSTOM" and not reaction_name:
                    reaction_name = identifier.get("value")

            # Extract reactants from inputs (ORD reaction_role is often None,
            # so treat all input components as reactants)
            reactants = []
            solvents = []
            catalysts = []
            reagents = []
            
            if "inputs" in rxn_json:
                for _, input_data in rxn_json["inputs"].items():
                    for component in input_data.get("components", []):
                        role = component.get("reaction_role") or "REACTANT"
                        amount = component.get("amount", {})
                        
                        for identifier in component.get("identifiers", []):
                            if identifier.get("type") == "SMILES" and "value" in identifier:
                                smiles = identifier["value"]
                                
                                if role == "REACTANT":
                                    reactants.append(smiles)
                                elif role == "SOLVENT":
                                    solvents.append((smiles, amount))
                                elif role == "CATALYST":
                                    catalysts.append((smiles, amount))
                                else:
                                    reagents.append((smiles, role, amount))
                                break

            # Extract products
            products = []
            if "outcomes" in rxn_json:
                for outcome in rxn_json["outcomes"]:
                    for product in outcome.get("products", []):
                        for identifier in product.get("identifiers", []):
                            if identifier.get("type") == "SMILES" and "value" in identifier:
                                products.append(identifier["value"])
                                break

            if not reactants or not products:
                return None

            reaction_smiles = f"{'.'.join(reactants)}>>{'.'.join(products)}"

            # Extract detailed conditions
            conditions = rxn_json.get("conditions", {})
            temperature = None
            pressure = None
            
            if "temperature" in conditions:
                temp_data = conditions["temperature"].get("setpoint", {})
                if "value" in temp_data:
                    temperature = {
                        "value": temp_data["value"],
                        "units": temp_data.get("units", "CELSIUS")
                    }
            
            if "pressure" in conditions:
                press_data = conditions["pressure"].get("setpoint", {})
                if "value" in press_data:
                    pressure = {
                        "value": press_data["value"],
                        "units": press_data.get("units", "BAR")
                    }

            # Extract procedure text from notes
            condition_text = ""
            if "notes" in rxn_json and "procedure_details" in rxn_json["notes"]:
                condition_text = rxn_json["notes"]["procedure_details"]

            # Extract yield
            yield_value = None
            for outcome in rxn_json.get("outcomes", []):
                for product in outcome.get("products", []):
                    for measurement in product.get("measurements", []):
                        if "YIELD" in measurement.get("type", ""):
                            pct = measurement.get("percentage", {})
                            if "value" in pct:
                                yield_value = pct["value"]
                                break

            return {
                "reaction_id": reaction_id,
                "reaction_name": reaction_name,
                "reaction_type": reaction_type,
                "reaction_smiles": reaction_smiles,
                "reactants": reactants,
                "products": products,
                "solvents": [s[0] for s in solvents],
                "catalysts": [c[0] for c in catalysts],
                "reagents": reagents,
                "temperature": temperature,
                "pressure": pressure,
                "condition_text": condition_text,
                "yield": yield_value,
                "source": "ORD",
            }
        except Exception as e:
            logger.error(f"Error parsing ORD reaction: {e}")
            return None