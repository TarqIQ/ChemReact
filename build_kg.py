#!/usr/bin/env python3
"""
Full ChemReact-KG Construction Pipeline
This builds a production-scale knowledge graph
"""

import os
import sys
import json
import logging
import gzip
import shutil
from pathlib import Path
from typing import List, Dict, Optional
from urllib.request import urlopen
import pandas as pd
from tqdm import tqdm

# Check dependencies
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors, rdMolDescriptors
except ImportError:
    print("ERROR: RDKit not installed. Install with: conda install -c conda-forge rdkit")
    sys.exit(1)

try:
    from neo4j import GraphDatabase
except ImportError:
    print("ERROR: Neo4j driver not installed. Install with: pip install neo4j")
    sys.exit(1)

try:
    from ord_schema import message_helpers
    from ord_schema.proto import dataset_pb2
    from google.protobuf.json_format import MessageToJson
    ORD_AVAILABLE = True
except ImportError:
    print("WARNING: ord-schema not installed. ORD extraction will be skipped.")
    ORD_AVAILABLE = False

# Create logs directory if it doesn't exist
os.makedirs('logs', exist_ok=True)

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/kg_construction.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


def setup_ord_data():
    """Setup helper - ensure ORD directory exists and download sample data if needed"""
    ord_path = Path('data/raw/ord')
    ord_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"ORD data directory: {ord_path.absolute()}")
    
    # Check if we need to download ORD sample data
    pb_files = list(ord_path.glob('*.pb')) + list(ord_path.glob('*.pb.gz'))
    
    if not pb_files:
        logger.info("No ORD dataset files found. Downloading sample datasets...")
        download_ord_sample_data(ord_path)
    else:
        logger.info(f"Found {len(pb_files)} existing ORD dataset files")
    
    return ord_path


def download_ord_sample_data(ord_path):
    """Provide instructions for downloading ORD datasets"""
    
    logger.info("")
    logger.info("=" * 70)
    logger.info("ORD DATASET SETUP")
    logger.info("=" * 70)
    logger.info("")
    logger.info("No ORD dataset files found.")
    logger.info("")
    logger.info("AUTOMATED DOWNLOAD (RECOMMENDED):")
    logger.info("-" * 70)
    logger.info("")
    logger.info("Windows users:")
    logger.info("  download_ord_data.bat")
    logger.info("")
    logger.info("Linux/Mac users:")
    logger.info("  bash download_ord_data.sh")
    logger.info("")
    logger.info("This will automatically download .pb.gz files from GitHub.")
    logger.info("")
    logger.info("MANUAL DOWNLOAD:")
    logger.info("-" * 70)
    logger.info("")
    logger.info("1. Visit: https://github.com/open-reaction-database/ord-data/tree/main/data")
    logger.info("")
    logger.info("2. Navigate to any folder (00, 01, 02, etc.)")
    logger.info("")
    logger.info("3. Download .pb.gz files by clicking on them:")
    logger.info("   - Example: ord_dataset-00005539a1e04c809a9a78647bea649c.pb.gz")
    logger.info("   - Click 'Download raw file' button")
    logger.info("")
    logger.info("4. Save downloaded files to:")
    logger.info(f"   {ord_path.absolute()}")
    logger.info("")
    logger.info("TIP: Start with 2-3 files for testing (~100-300MB total)")
    logger.info("     Each file contains ~1000-5000 reactions")
    logger.info("")
    logger.info("=" * 70)
    logger.info("")
    logger.warning("Continuing with sample data only (2 reactions)")
    logger.warning("Add .pb.gz files to scale up the knowledge graph")





def download_file(url, filepath, chunk_size=8192, max_retries=3):
    """Download a file with progress bar and retry logic"""
    from urllib.error import URLError, HTTPError
    import time
    
    for attempt in range(max_retries):
        try:
            logger.debug(f"Attempt {attempt + 1}/{max_retries}: Downloading {url}")
            
            with urlopen(url) as response:
                total_size = int(response.headers.get('content-length', 0))
                
                with open(filepath, 'wb') as out_file:
                    if total_size > 0:
                        with tqdm(total=total_size, unit='B', unit_scale=True, desc=filepath.name) as pbar:
                            while True:
                                chunk = response.read(chunk_size)
                                if not chunk:
                                    break
                                out_file.write(chunk)
                                pbar.update(len(chunk))
                    else:
                        # No content-length header, download without progress
                        downloaded = 0
                        while True:
                            chunk = response.read(chunk_size)
                            if not chunk:
                                break
                            out_file.write(chunk)
                            downloaded += len(chunk)
                            if downloaded % (1024 * 1024) == 0:  # Log every MB
                                logger.debug(f"Downloaded {downloaded / 1024 / 1024:.1f} MB...")
            
            file_size = filepath.stat().st_size / 1024 / 1024
            logger.info(f"   Downloaded successfully ({file_size:.1f} MB)")
            return True
            
        except (URLError, HTTPError) as e:
            logger.warning(f"   Download attempt {attempt + 1} failed: {e}")
            if filepath.exists():
                filepath.unlink()
            
            if attempt < max_retries - 1:
                wait_time = 2 ** attempt  # Exponential backoff: 1s, 2s, 4s
                logger.info(f"   Retrying in {wait_time} seconds...")
                time.sleep(wait_time)
            continue
            
        except Exception as e:
            logger.error(f"Download failed: {e}")
            if filepath.exists():
                filepath.unlink()
            raise
    
    # All retries failed
    logger.error(f"Failed to download after {max_retries} attempts")
    if filepath.exists():
        filepath.unlink()
    return False


class DataExtractor:
    """Extract reactions from multiple sources including ORD"""
    
    def __init__(self):
        self.ord_available = ORD_AVAILABLE
        logger.info(f"DataExtractor initialized. ORD available: {ORD_AVAILABLE}")
        logger.info(f"DataExtractor initialized. ORD available: {ORD_AVAILABLE}")
    def extract_from_ord(self, limit=None):
        """Extract reactions from Open Reaction Database
        
        Args:
            limit: Maximum number of reactions to extract (None for all)
            
        Returns:
            DataFrame containing extracted reaction data
        """
        if not ORD_AVAILABLE:
            logger.warning("ORD not available, skipping...")
            return pd.DataFrame()
        
        logger.info(f"Extracting reactions from ORD (limit={limit})...")
        
        ord_data_path = 'data/raw/ord'
        if not os.path.exists(ord_data_path):
            logger.warning(f"ORD dataset directory not found: {ord_data_path}")
            logger.info("To use ORD data:")
            logger.info("  1. Download ORD datasets from: https://github.com/Open-Reaction-Database/ord-data/data")
            logger.info("  2. Place .pb or .pb.gz files in data/raw/ord/")
            logger.info("  3. Run this script again")
            return pd.DataFrame()
        
        reactions = []
        pb_files = list(Path(ord_data_path).glob('*.pb')) + list(Path(ord_data_path).glob('*.pb.gz'))
        
        if not pb_files:
            logger.warning(f"No .pb or .pb.gz files found in {ord_data_path}")
            return pd.DataFrame()
        
        logger.info(f"Found {len(pb_files)} ORD dataset files")
        
        for pb_file in pb_files:
            if limit and len(reactions) >= limit:
                break
            
            try:
                logger.debug(f"Loading {pb_file.name}...")
                
                # Load the dataset using ord_schema
                # message_helpers.load_message handles both .pb and .pb.gz files
                # It automatically detects gzip compression
                try:
                    dataset = message_helpers.load_message(str(pb_file), dataset_pb2.Dataset)
                except Exception as load_error:
                    # If .pb.gz fails, try reading as plain .pb
                    if pb_file.suffix == '.gz':
                        logger.debug(f"Gzip loading failed, trying plain protobuf: {load_error}")
                        with open(pb_file, 'rb') as f:
                            dataset = dataset_pb2.Dataset()
                            dataset.ParseFromString(f.read())
                    else:
                        raise
                
                logger.info(f"Loaded dataset with {len(dataset.reactions)} reactions")
                
                # Parse each reaction
                for reaction in dataset.reactions:
                    if limit and len(reactions) >= limit:
                        break
                    
                    parsed = self._parse_ord_reaction(reaction)
                    if parsed:
                        reactions.append(parsed)
                
            except Exception as e:
                logger.error(f"Error loading {pb_file}: {e}")
                continue
        
        logger.info(f"Successfully extracted {len(reactions)} reactions from ORD")
        return pd.DataFrame(reactions)
    
    def _parse_ord_reaction(self, reaction):
        """Parse ORD reaction object using MessageToJson"""
        try:
            # Convert protobuf to JSON for easier parsing
            rxn_json = json.loads(
                MessageToJson(
                    message=reaction,
                    including_default_value_fields=False,
                    preserving_proto_field_name=True,
                )
            )
            
            # Extract basic info
            reaction_id = rxn_json.get('reaction_id', f"ord_{hash(str(reaction))}")
            
            # Extract SMILES from inputs (reactants)
            reactants = []
            if 'inputs' in rxn_json:
                for input_key, input_data in rxn_json['inputs'].items():
                    if 'components' in input_data:
                        for component in input_data['components']:
                            if 'identifiers' in component:
                                for identifier in component['identifiers']:
                                    if identifier.get('type') == 'SMILES' and 'value' in identifier:
                                        reactants.append(identifier['value'])
                                        break
            
            # Extract SMILES from outcomes (products)
            products = []
            if 'outcomes' in rxn_json:
                for outcome in rxn_json['outcomes']:
                    if 'products' in outcome:
                        for product in outcome['products']:
                            if 'identifiers' in product:
                                for identifier in product['identifiers']:
                                    if identifier.get('type') == 'SMILES' and 'value' in identifier:
                                        products.append(identifier['value'])
                                        break
            
            if not reactants or not products:
                logger.debug(f"Skipping reaction {reaction_id}: missing reactants or products")
                return None
            
            # Build reaction SMILES
            reaction_smiles = f"{'.'.join(reactants)}>>{'.'.join(products)}"
            
            # Extract conditions
            conditions = {}
            if 'conditions' in rxn_json:
                cond = rxn_json['conditions']
                if 'temperature' in cond and 'setpoint' in cond['temperature']:
                    if 'value' in cond['temperature']['setpoint']:
                        conditions['temperature'] = cond['temperature']['setpoint']['value']
                if 'pressure' in cond and 'setpoint' in cond['pressure']:
                    if 'value' in cond['pressure']['setpoint']:
                        conditions['pressure'] = cond['pressure']['setpoint']['value']
                if 'stirring' in cond and 'rate' in cond['stirring']:
                    if 'value' in cond['stirring']['rate']:
                        conditions['stirring'] = cond['stirring']['rate']['value']
            
            # Extract yield
            yield_value = None
            if 'outcomes' in rxn_json:
                for outcome in rxn_json['outcomes']:
                    if 'products' in outcome:
                        for product in outcome['products']:
                            if 'measurements' in product:
                                for measurement in product['measurements']:
                                    if 'YIELD' in measurement.get('type', ''):
                                        if 'percentage' in measurement and 'value' in measurement['percentage']:
                                            yield_value = measurement['percentage']['value']
                                            break
            
            return {
                'reaction_id': reaction_id,
                'reaction_smiles': reaction_smiles,
                'reactants': reactants,
                'products': products,
                'conditions': conditions,
                'yield': yield_value,
                'source': 'ORD'
            }
            
        except Exception as e:
            logger.error(f"Error parsing ORD reaction: {e}", exc_info=True)
            return None
            return None
    
    def extract_from_json(self, filepath):
        """Extract reactions from JSON file"""
        logger.info(f"Loading reactions from {filepath}...")
        
        if not os.path.exists(filepath):
            logger.warning(f"File not found: {filepath}")
            return pd.DataFrame()
        
        with open(filepath) as f:
            data = json.load(f)
        
        return pd.DataFrame(data)
    
    def combine_sources(self, ord_limit=None):
        """Combine reactions from all sources"""
        all_reactions = []
        
        # Load ORD first (primary source)
        if ORD_AVAILABLE:
            ord_df = self.extract_from_ord(limit=ord_limit)
            if not ord_df.empty:
                all_reactions.append(ord_df)
                logger.info(f"Loaded {len(ord_df)} reactions from ORD")
        
        # Load sample data as fallback/supplement
        sample_df = self.extract_from_json('data/raw/sample_reactions.json')
        if not sample_df.empty:
            all_reactions.append(sample_df)
        
        # Load Organic Syntheses if available
        orgsyn_df = self.extract_from_json('data/raw/orgsyn_procedures.json')
        if not orgsyn_df.empty:
            all_reactions.append(orgsyn_df)
        
        # Combine all
        if all_reactions:
            combined = pd.concat(all_reactions, ignore_index=True)
            logger.info(f"Combined {len(combined)} total reactions")
            return combined
        else:
            logger.error("No reactions found from any source!")
            return pd.DataFrame()


class MoleculeStandardizer:
    """Standardize and compute properties for molecules"""
    
    def __init__(self):
        self.processed = {}
    
    def standardize_smiles(self, smiles):
        """Convert to canonical SMILES"""
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            return Chem.MolToSmiles(mol)
        except:
            return None
    
    def compute_properties(self, smiles):
        """Compute molecular properties"""
        if smiles in self.processed:
            return self.processed[smiles]
        
        try:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                return None
            
            props = {
                'smiles': Chem.MolToSmiles(mol),
                'inchi': Chem.MolToInchi(mol),
                'inchikey': Chem.MolToInchiKey(mol),
                'molecular_weight': Descriptors.ExactMolWt(mol),
                'formula': rdMolDescriptors.CalcMolFormula(mol),
                'num_atoms': mol.GetNumAtoms(),
                'num_heavy_atoms': mol.GetNumHeavyAtoms(),
                'logp': Descriptors.MolLogP(mol),
                'tpsa': Descriptors.TPSA(mol),
                'num_rotatable_bonds': Descriptors.NumRotatableBonds(mol),
                'num_hbd': Descriptors.NumHDonors(mol),
                'num_hba': Descriptors.NumHAcceptors(mol),
                'num_rings': Descriptors.RingCount(mol)
            }
            
            self.processed[smiles] = props
            return props
            
        except Exception as e:
            logger.debug(f"Error processing {smiles}: {e}")
            return None
    
    def process_reactions(self, reactions_df):
        """Process all molecules in reactions"""
        logger.info("Standardizing molecules...")
        
        molecules = {}
        
        for _, rxn in tqdm(reactions_df.iterrows(), total=len(reactions_df)):
            # Process reactants
            for smiles in rxn['reactants']:
                canonical = self.standardize_smiles(smiles)
                if canonical and canonical not in molecules:
                    props = self.compute_properties(canonical)
                    if props:
                        molecules[canonical] = props
            
            # Process products
            for smiles in rxn['products']:
                canonical = self.standardize_smiles(smiles)
                if canonical and canonical not in molecules:
                    props = self.compute_properties(canonical)
                    if props:
                        molecules[canonical] = props
        
        logger.info(f"Processed {len(molecules)} unique molecules")
        return pd.DataFrame(list(molecules.values()))


class TemplateExtractor:
    """Extract reaction templates"""
    
    def extract_templates(self, reactions_df):
        """Extract simple templates based on reaction class"""
        logger.info("Extracting reaction templates...")
        
        templates = {}
        
        for _, rxn in reactions_df.iterrows():
            rxn_class = rxn.get('reaction_class', 'unknown')
            template_id = f"template_{rxn_class}"
            
            if template_id not in templates:
                templates[template_id] = {
                    'template_id': template_id,
                    'reaction_class': rxn_class,
                    'count': 0,
                    'avg_yield': [],
                    'example_reactions': []
                }
            
            templates[template_id]['count'] += 1
            
            if rxn.get('yield'):
                templates[template_id]['avg_yield'].append(rxn['yield'])
            
            if len(templates[template_id]['example_reactions']) < 10:
                templates[template_id]['example_reactions'].append(rxn['reaction_id'])
        
        # Calculate average yields
        for template in templates.values():
            if template['avg_yield']:
                template['avg_yield'] = sum(template['avg_yield']) / len(template['avg_yield'])
            else:
                template['avg_yield'] = None
        
        logger.info(f"Extracted {len(templates)} templates")
        return pd.DataFrame(list(templates.values()))


class PropertyScorer:
    """Score reactions for greenness and complexity"""
    
    def score_greenness(self, reaction_data):
        """Score based on green chemistry principles"""
        score = 100.0
        
        conditions = reaction_data.get('conditions', {})
        
        # Penalize hazardous solvents
        hazardous_solvents = ['DMF', 'DCM', 'dichloromethane', 'chloroform', 'benzene']
        solvent = conditions.get('solvent', '')
        if any(h in str(solvent).lower() for h in hazardous_solvents):
            score -= 30
        
        # Reward water
        if 'water' in str(solvent).lower():
            score += 20
        
        # Penalize heavy metal catalysts
        catalyst = conditions.get('catalyst', '')
        if any(metal in str(catalyst) for metal in ['Pd', 'Pt', 'Rh', 'Ir', 'Ru']):
            score -= 20
        
        # Reward high yields
        if reaction_data.get('yield'):
            score += (reaction_data['yield'] - 50) / 5  # Scale yield contribution
        
        return max(0, min(100, score))
    
    def add_scores(self, reactions_df):
        """Add greenness scores to reactions"""
        logger.info("Computing greenness scores...")
        
        scores = []
        for _, rxn in tqdm(reactions_df.iterrows(), total=len(reactions_df)):
            score = self.score_greenness(rxn.to_dict())
            scores.append(score)
        
        reactions_df['greenness_score'] = scores
        return reactions_df


class Neo4jPopulator:
    """Populate Neo4j database"""
    
    def __init__(self, uri, user, password):
        self.driver = GraphDatabase.driver(uri, auth=(user, password))
    
    def close(self):
        self.driver.close()
    
    def create_constraints(self):
        """Create database constraints and indexes"""
        logger.info("Creating Neo4j constraints and indexes...")
        
        with self.driver.session() as session:
            # Constraints
            session.run("""
                CREATE CONSTRAINT molecule_smiles IF NOT EXISTS
                FOR (m:Molecule) REQUIRE m.smiles IS UNIQUE
            """)
            
            session.run("""
                CREATE CONSTRAINT reaction_id IF NOT EXISTS
                FOR (r:Reaction) REQUIRE r.reaction_id IS UNIQUE
            """)
            
            # Indexes
            session.run("""
                CREATE INDEX molecule_inchikey IF NOT EXISTS
                FOR (m:Molecule) ON (m.inchikey)
            """)
            
            session.run("""
                CREATE INDEX reaction_class IF NOT EXISTS
                FOR (r:Reaction) ON (r.reaction_class)
            """)
    
    def populate_molecules(self, molecules_df, batch_size=1000):
        """Populate molecule nodes"""
        logger.info(f"Populating {len(molecules_df)} molecules...")
        
        with self.driver.session() as session:
            for i in tqdm(range(0, len(molecules_df), batch_size)):
                batch = molecules_df.iloc[i:i+batch_size]
                
                for _, mol in batch.iterrows():
                    session.run("""
                        MERGE (m:Molecule {smiles: $smiles})
                        SET m.inchi = $inchi,
                            m.inchikey = $inchikey,
                            m.molecular_weight = $mw,
                            m.formula = $formula,
                            m.num_atoms = $num_atoms,
                            m.logp = $logp,
                            m.tpsa = $tpsa
                    """, 
                    smiles=mol['smiles'],
                    inchi=mol.get('inchi'),
                    inchikey=mol.get('inchikey'),
                    mw=mol.get('molecular_weight'),
                    formula=mol.get('formula'),
                    num_atoms=mol.get('num_atoms'),
                    logp=mol.get('logp'),
                    tpsa=mol.get('tpsa'))
    
    def populate_reactions(self, reactions_df, batch_size=1000):
        """Populate reaction nodes and relationships"""
        logger.info(f"Populating {len(reactions_df)} reactions...")
        
        with self.driver.session() as session:
            for i in tqdm(range(0, len(reactions_df), batch_size)):
                batch = reactions_df.iloc[i:i+batch_size]
                
                for _, rxn in batch.iterrows():
                    # Create reaction node
                    session.run("""
                        MERGE (r:Reaction {reaction_id: $rxn_id})
                        SET r.reaction_smiles = $rxn_smiles,
                            r.reaction_class = $rxn_class,
                            r.yield = $reaction_yield,
                            r.greenness_score = $greenness,
                            r.source = $source
                    """,
                    rxn_id=rxn['reaction_id'],
                    rxn_smiles=rxn.get('reaction_smiles'),
                    rxn_class=rxn.get('reaction_class'),
                    reaction_yield=rxn.get('yield'),
                    greenness=rxn.get('greenness_score'),
                    source=rxn.get('source'))
                    
                    # Link reactants
                    if isinstance(rxn['reactants'], list):
                        for reactant in rxn['reactants']:
                            canonical = Chem.MolToSmiles(Chem.MolFromSmiles(reactant))
                            session.run("""
                                MATCH (m:Molecule {smiles: $smiles})
                                MATCH (r:Reaction {reaction_id: $rxn_id})
                                MERGE (m)-[:REACTANT_IN]->(r)
                            """, smiles=canonical, rxn_id=rxn['reaction_id'])
                    
                    # Link products
                    if isinstance(rxn['products'], list):
                        for product in rxn['products']:
                            canonical = Chem.MolToSmiles(Chem.MolFromSmiles(product))
                            session.run("""
                                MATCH (m:Molecule {smiles: $smiles})
                                MATCH (r:Reaction {reaction_id: $rxn_id})
                                MERGE (m)-[:PRODUCT_OF]->(r)
                            """, smiles=canonical, rxn_id=rxn['reaction_id'])
    
    def populate_templates(self, templates_df):
        """Populate template nodes"""
        logger.info(f"Populating {len(templates_df)} templates...")
        
        with self.driver.session() as session:
            for _, template in tqdm(templates_df.iterrows(), total=len(templates_df)):
                session.run("""
                    MERGE (t:Template {template_id: $template_id})
                    SET t.reaction_class = $rxn_class,
                        t.count = $count,
                        t.avg_yield = $avg_yield
                """,
                template_id=template['template_id'],
                rxn_class=template['reaction_class'],
                count=template['count'],
                avg_yield=template.get('avg_yield'))
                
                # Link to reactions
                for rxn_id in template.get('example_reactions', []):
                    session.run("""
                        MATCH (r:Reaction {reaction_id: $rxn_id})
                        MATCH (t:Template {template_id: $template_id})
                        MERGE (r)-[:MATCHES_TEMPLATE]->(t)
                    """, rxn_id=rxn_id, template_id=template['template_id'])


def main(ord_limit=None):
    """Main pipeline"""
    print("""
    ============================================================
    ChemReact Full KG Construction Pipeline
    ============================================================
    """)
    
    # Create output directories
    os.makedirs('logs', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('output', exist_ok=True)
    
    # Setup ORD data directory
    ord_path = setup_ord_data()
    
    # Initialize components
    extractor = DataExtractor()
    standardizer = MoleculeStandardizer()
    template_extractor = TemplateExtractor()
    scorer = PropertyScorer()
    
    # Phase 1: Extract data
    logger.info("=" * 60)
    logger.info("PHASE 1: Data Extraction")
    logger.info("=" * 60)
    reactions_df = extractor.combine_sources(ord_limit=ord_limit)
    
    if reactions_df.empty:
        logger.error("No reactions extracted! Exiting.")
        return
    
    # Save intermediate
    reactions_df.to_csv('data/processed/01_extracted_reactions.csv', index=False)
    
    # Phase 2: Standardize molecules
    logger.info("=" * 60)
    logger.info("PHASE 2: Molecule Standardization")
    logger.info("=" * 60)
    molecules_df = standardizer.process_reactions(reactions_df)
    molecules_df.to_csv('data/processed/02_molecules.csv', index=False)
    
    # Phase 3: Extract templates
    logger.info("=" * 60)
    logger.info("PHASE 3: Template Extraction")
    logger.info("=" * 60)
    templates_df = template_extractor.extract_templates(reactions_df)
    templates_df.to_csv('data/processed/03_templates.csv', index=False)
    
    # Phase 4: Score properties
    logger.info("=" * 60)
    logger.info("PHASE 4: Property Scoring")
    logger.info("=" * 60)
    reactions_df = scorer.add_scores(reactions_df)
    reactions_df.to_csv('data/processed/04_reactions_scored.csv', index=False)
    
    # Phase 5: Populate Neo4j
    logger.info("=" * 60)
    logger.info("PHASE 5: Neo4j Population")
    logger.info("=" * 60)
    
    populator = Neo4jPopulator(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password"
    )
    
    try:
        populator.create_constraints()
        populator.populate_molecules(molecules_df)
        populator.populate_reactions(reactions_df)
        populator.populate_templates(templates_df)
    finally:
        populator.close()
    
    # Print statistics
    logger.info("=" * 60)
    logger.info("KG CONSTRUCTION COMPLETE!")
    logger.info("=" * 60)
    
    stats = {
        'molecules': len(molecules_df),
        'reactions': len(reactions_df),
        'templates': len(templates_df),
        'avg_greenness': reactions_df['greenness_score'].mean() if 'greenness_score' in reactions_df.columns else 0.0,
    }
    
    # Add sources if available
    if 'source' in reactions_df.columns:
        stats['sources'] = reactions_df['source'].value_counts().to_dict()
    else:
        stats['sources'] = {'unknown': len(reactions_df)}
    
    print("\nKG Statistics:")
    print(f"  Molecules: {stats['molecules']:,}")
    print(f"  Reactions: {stats['reactions']:,}")
    print(f"  Templates: {stats['templates']:,}")
    print(f"  Avg Greenness Score: {stats['avg_greenness']:.2f}")
    print(f"\nData Sources:")
    for source, count in stats['sources'].items():
        print(f"  {source}: {count:,}")
    
    # Save statistics
    with open('output/full_kg_statistics.json', 'w') as f:
        json.dump(stats, f, indent=2)
    
    print("\n[OK] Full KG construction complete!")
    print("   View in Neo4j Browser: http://localhost:7474")
    print("   Query example: MATCH (n) RETURN count(n)")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser()
    parser.add_argument('--ord-limit', type=int, help='Limit ORD reactions (for testing)')
    args = parser.parse_args()
    
    main(ord_limit=args.ord_limit)