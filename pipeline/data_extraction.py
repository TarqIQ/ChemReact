# pipeline/01_data_extraction.py

import json
import logging
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)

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
        
    def extract_from_ord(self, limit=None, ord_dir: str = "../data/raw/ord"):
        """Extract reactions from local ORD .pb/.pb.gz files, resuming from last position"""
        if not self.ord_available:
            logger.warning("ORD utilities unavailable; skipping ORD extraction")
            return pd.DataFrame()

        ord_path = Path(ord_dir)
        pb_files = sorted(list(ord_path.glob("*.pb")) + list(ord_path.glob("*.pb.gz")))
        if not pb_files:
            logger.warning(f"No ORD files found in {ord_path}")
            return pd.DataFrame()

        reactions = []
        loaded = 0
        
        # Resume from last position
        start_file_idx = self._ord_file_index
        start_rxn_offset = self._ord_reaction_offset
        
        for file_idx in range(start_file_idx, len(pb_files)):
            pb_file = pb_files[file_idx]
            try:
                dataset = self._message_helpers.load_message(str(pb_file), self._dataset_pb2.Dataset)
                
                for rxn_idx, reaction in enumerate(dataset.reactions):
                    # Skip reactions already processed in previous batches
                    if file_idx == start_file_idx and rxn_idx < start_rxn_offset:
                        continue
                    
                    if limit and loaded >= limit:
                        # Save position for next batch
                        self._ord_file_index = file_idx
                        self._ord_reaction_offset = rxn_idx
                        break
                    
                    parsed = self._parse_ord_reaction(reaction)
                    if parsed:
                        reactions.append(parsed)
                        loaded += 1
                
                if limit and loaded >= limit:
                    break
                
                # Move to next file
                self._ord_file_index = file_idx + 1
                self._ord_reaction_offset = 0
                    
            except Exception as e:
                logger.error(f"Error loading {pb_file}: {e}")
                continue

        if len(reactions) == 0:
            logger.info("No more ORD reactions to extract")
        else:
            logger.info(f"Extracted {len(reactions)} reactions from ORD")
        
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
    
    def _parse_ord_reaction(self, reaction):
        """Parse a single ORD reaction protobuf into dict with rich metadata"""
        try:
            rxn_json = json.loads(
                self._message_to_json(
                    message=reaction,
                    including_default_value_fields=False,
                    preserving_proto_field_name=True,
                )
            )

            reaction_id = rxn_json.get("reaction_id", f"ord_{hash(str(reaction))}")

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

            # Extract reactants with roles
            reactants = []
            solvents = []
            catalysts = []
            reagents = []
            
            if "inputs" in rxn_json:
                for _, input_data in rxn_json["inputs"].items():
                    for component in input_data.get("components", []):
                        role = component.get("reaction_role", "UNKNOWN")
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