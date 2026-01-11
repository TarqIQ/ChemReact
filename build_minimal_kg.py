#!/usr/bin/env python3
"""
Minimal Working ChemReact KG Construction
This is a simplified version that works with basic dependencies
"""

import json
import os
from pathlib import Path
import logging
from typing import List, Dict
import sys

# Basic dependencies that are commonly available
try:
    from rdkit import Chem
    from rdkit.Chem import AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    print("WARNING: RDKit not installed. Some features will be limited.")
    RDKIT_AVAILABLE = False

try:
    from neo4j import GraphDatabase
    NEO4J_AVAILABLE = True
except ImportError:
    print("WARNING: Neo4j driver not installed. Will save to JSON instead.")
    NEO4J_AVAILABLE = False

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class MinimalKGBuilder:
    """Minimal KG builder with only essential dependencies"""
    
    def __init__(self, config_path='config/pipeline_config.yaml'):
        self.config = self.load_config(config_path)
        self.reactions = []
        self.molecules = {}
        self.templates = {}
        self.conditions = []
        
    def load_config(self, path):
        """Load configuration (simple JSON fallback if YAML not available)"""
        try:
            import yaml
            with open(path) as f:
                return yaml.safe_load(f)
        except Exception as e:
            print(f"Warning: Failed to load YAML config ({e}), using fallback config.")
            # Fallback to hardcoded config
            return {
                'data_sources': {
                    'sample_data': {
                        'enabled': True,
                        'path': 'data/raw/sample_reactions.json'
                    }
                },
                'ontologies': {
                    'reagents': 'data/ontologies/reagent_ontology.json',
                    'solvents': 'data/ontologies/solvent_taxonomy.json',
                    'mechanisms': 'data/ontologies/mechanism_taxonomy.json'
                },
                'neo4j': {
                    'uri': 'bolt://localhost:7687',
                    'user': 'neo4j',
                    'password': 'chemreact123'
                }
            }
    
    def build_kg(self):
        """Main pipeline"""
        logger.info("Starting minimal KG construction...")
        
        # Step 1: Load data
        logger.info("Step 1: Loading data...")
        self.load_sample_data()
        
        # Step 2: Process molecules
        logger.info("Step 2: Processing molecules...")
        self.process_molecules()
        
        # Step 3: Extract simple templates
        logger.info("Step 3: Extracting templates...")
        self.extract_templates()
        
        # Step 4: Process conditions
        logger.info("Step 4: Processing conditions...")
        self.process_conditions()
        
        # Step 5: Save to Neo4j or JSON
        logger.info("Step 5: Saving KG...")
        if NEO4J_AVAILABLE:
            self.save_to_neo4j()
        else:
            self.save_to_json()
        
        # Step 6: Print statistics
        self.print_statistics()
        
        logger.info("KG construction complete!")
    
    def load_sample_data(self):
        """Load sample reactions"""
        sample_path = self.config['data_sources']['sample_data']['path']
        
        if not os.path.exists(sample_path):
            logger.warning(f"Sample data not found at {sample_path}. Creating default...")
            self.create_default_sample_data(sample_path)
        
        with open(sample_path) as f:
            self.reactions = json.load(f)
        
        logger.info(f"Loaded {len(self.reactions)} reactions")
    
    def create_default_sample_data(self, path):
        """Create default sample data if missing"""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        
        sample_reactions = [
            {
                "reaction_id": "sample_001",
                "reaction_smiles": "CCO.CC(=O)O>>CCOC(=O)C",
                "reactants": ["CCO", "CC(=O)O"],
                "products": ["CCOC(=O)C"],
                "conditions": {
                    "solvent": "toluene",
                    "temperature": 110,
                    "catalyst": "H2SO4",
                    "time": 4
                },
                "yield": 85,
                "reaction_class": "esterification",
                "mechanism": "SN2"
            },
            {
                "reaction_id": "sample_002",
                "reaction_smiles": "c1ccccc1Br.C=C>>c1ccccc1C=C",
                "reactants": ["c1ccccc1Br", "C=C"],
                "products": ["c1ccccc1C=C"],
                "conditions": {
                    "solvent": "DMF",
                    "temperature": 100,
                    "catalyst": "Pd(PPh3)4",
                    "base": "K2CO3",
                    "time": 12
                },
                "yield": 72,
                "reaction_class": "heck",
                "mechanism": "heck"
            },
            {
                "reaction_id": "sample_003",
                "reaction_smiles": "CC(C)=O.NCC>>CC(C)=NCC",
                "reactants": ["CC(C)=O", "NCC"],
                "products": ["CC(C)=NCC"],
                "conditions": {
                    "solvent": "ethanol",
                    "temperature": 25,
                    "time": 2
                },
                "yield": 90,
                "reaction_class": "imine_formation",
                "mechanism": "addition"
            }
        ]
        
        with open(path, 'w') as f:
            json.dump(sample_reactions, f, indent=2)
    
    def process_molecules(self):
        """Process and standardize molecules"""
        for rxn in self.reactions:
            # Process reactants
            for smiles in rxn['reactants']:
                if smiles not in self.molecules:
                    self.molecules[smiles] = self.create_molecule_entry(smiles)
            
            # Process products
            for smiles in rxn['products']:
                if smiles not in self.molecules:
                    self.molecules[smiles] = self.create_molecule_entry(smiles)
        
        logger.info(f"Processed {len(self.molecules)} unique molecules")
    
    def create_molecule_entry(self, smiles):
        """Create molecule entry with properties"""
        entry = {
            'smiles': smiles,
            'inchi': None,
            'inchikey': None,
            'molecular_weight': None,
            'formula': None
        }
        
        if RDKIT_AVAILABLE:
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    entry['smiles'] = Chem.MolToSmiles(mol)  # Canonical
                    entry['inchi'] = Chem.MolToInchi(mol)
                    entry['inchikey'] = Chem.MolToInchiKey(mol)
                    entry['molecular_weight'] = Descriptors.ExactMolWt(mol)
                    entry['formula'] = Chem.rdMolDescriptors.CalcMolFormula(mol)
            except Exception as e:
                logger.warning(f"Error processing {smiles}: {e}")
        
        return entry
    
    def extract_templates(self):
        """Extract simple reaction templates"""
        for rxn in self.reactions:
            template_id = f"template_{rxn['reaction_class']}"
            
            if template_id not in self.templates:
                self.templates[template_id] = {
                    'template_id': template_id,
                    'reaction_class': rxn['reaction_class'],
                    'count': 0,
                    'example_reactions': []
                }
            
            self.templates[template_id]['count'] += 1
            if len(self.templates[template_id]['example_reactions']) < 5:
                self.templates[template_id]['example_reactions'].append(rxn['reaction_id'])
        
        logger.info(f"Extracted {len(self.templates)} templates")
    
    def process_conditions(self):
        """Process reaction conditions"""
        for rxn in self.reactions:
            condition_entry = {
                'reaction_id': rxn['reaction_id'],
                'solvent': rxn['conditions'].get('solvent'),
                'temperature': rxn['conditions'].get('temperature'),
                'catalyst': rxn['conditions'].get('catalyst'),
                'base': rxn['conditions'].get('base'),
                'time': rxn['conditions'].get('time')
            }
            self.conditions.append(condition_entry)
    
    def save_to_neo4j(self):
        """Save to Neo4j database"""
        try:
            print("Connecting to Neo4j...", self.config['neo4j']['user'], self.config['neo4j']['password'])
            driver = GraphDatabase.driver(
                self.config['neo4j']['uri'],
                auth=(self.config['neo4j']['user'], self.config['neo4j']['password'])
            )
            
            with driver.session() as session:
                # Create constraints
                session.run("""
                    CREATE CONSTRAINT molecule_smiles IF NOT EXISTS
                    FOR (m:Molecule) REQUIRE m.smiles IS UNIQUE
                """)
                
                # Add molecules
                for smiles, mol_data in self.molecules.items():
                    session.run("""
                        MERGE (m:Molecule {smiles: $smiles})
                        SET m.inchi = $inchi,
                            m.inchikey = $inchikey,
                            m.molecular_weight = $mw,
                            m.formula = $formula
                    """, 
                    smiles=smiles,
                    inchi=mol_data['inchi'],
                    inchikey=mol_data['inchikey'],
                    mw=mol_data['molecular_weight'],
                    formula=mol_data['formula'])
                
                # Add reactions
                for rxn in self.reactions:
                    session.run("""
                        CREATE (r:Reaction {
                            reaction_id: $rxn_id,
                            reaction_smiles: $rxn_smiles,
                            reaction_class: $rxn_class,
                            mechanism: $mechanism,
                            yield: $reaction_yield
                        })
                    """,
                    rxn_id=rxn['reaction_id'],
                    rxn_smiles=rxn['reaction_smiles'],
                    rxn_class=rxn['reaction_class'],
                    mechanism=rxn.get('mechanism'),
                    reaction_yield=rxn['yield'])
                    
                    # Link reactants
                    for reactant in rxn['reactants']:
                        session.run("""
                            MATCH (m:Molecule {smiles: $smiles})
                            MATCH (r:Reaction {reaction_id: $rxn_id})
                            MERGE (m)-[:REACTANT_IN]->(r)
                        """, smiles=reactant, rxn_id=rxn['reaction_id'])
                    
                    # Link products
                    for product in rxn['products']:
                        session.run("""
                            MATCH (m:Molecule {smiles: $smiles})
                            MATCH (r:Reaction {reaction_id: $rxn_id})
                            MERGE (m)-[:PRODUCT_OF]->(r)
                        """, smiles=product, rxn_id=rxn['reaction_id'])
            
            driver.close()
            logger.info("Successfully saved to Neo4j")
            
        except Exception as e:
            logger.error(f"Error saving to Neo4j: {e}")
            logger.info("Falling back to JSON export...")
            self.save_to_json()
    
    def save_to_json(self):
        """Save to JSON files as fallback"""
        os.makedirs('output', exist_ok=True)
        
        # Save molecules
        with open('output/molecules.json', 'w') as f:
            json.dump(list(self.molecules.values()), f, indent=2)
        
        # Save reactions
        with open('output/reactions.json', 'w') as f:
            json.dump(self.reactions, f, indent=2)
        
        # Save templates
        with open('output/templates.json', 'w') as f:
            json.dump(list(self.templates.values()), f, indent=2)
        
        # Save conditions
        with open('output/conditions.json', 'w') as f:
            json.dump(self.conditions, f, indent=2)
        
        logger.info("Saved KG to JSON files in output/")
    
    def print_statistics(self):
        """Print KG statistics"""
        print("\n" + "="*50)
        print("ChemReact-KG Statistics")
        print("="*50)
        print(f"Molecules: {len(self.molecules)}")
        print(f"Reactions: {len(self.reactions)}")
        print(f"Templates: {len(self.templates)}")
        print(f"Conditions: {len(self.conditions)}")
        print("="*50 + "\n")
        
        # Save statistics
        stats = {
            'molecules': len(self.molecules),
            'reactions': len(self.reactions),
            'templates': len(self.templates),
            'conditions': len(self.conditions)
        }
        
        os.makedirs('output', exist_ok=True)
        with open('output/kg_statistics.json', 'w') as f:
            json.dump(stats, f, indent=2)


def main():
    """Main entry point"""
    print("""
    ╔══════════════════════════════════════════════════════════╗
    ║        ChemReact Minimal KG Builder v1.0                 ║
    ║                                                          ║
    ║  This is a simplified version that works with            ║
    ║  minimal dependencies (RDKit + Neo4j optional)           ║
    ╚══════════════════════════════════════════════════════════╝
    """)
    
    # Check dependencies
    print("Checking dependencies...")
    print(f"  RDKit: {'✓ Available' if RDKIT_AVAILABLE else '✗ Not installed (limited functionality)'}")
    print(f"  Neo4j: {'✓ Available' if NEO4J_AVAILABLE else '✗ Not installed (will save to JSON)'}")
    print()
    
    # Build KG
    builder = MinimalKGBuilder()
    builder.build_kg()
    
    print("\nSuccess! Your minimal KG has been created.")
    print("\nNext steps:")
    print("  1. Check output/ directory for JSON files")
    if NEO4J_AVAILABLE:
        print("  2. View KG in Neo4j Browser at http://localhost:7474")
    else:
        print("  2. Install Neo4j to enable graph database features")
    print("  3. Expand with more data sources")


if __name__ == '__main__':
    main()