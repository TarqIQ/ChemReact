# pipeline/07_graph_population.py

from neo4j import GraphDatabase
import json
from typing import Dict, List

class GraphPopulator:
    """Populate Neo4j graph database with chemical knowledge"""
    
    def __init__(self, uri, user, password):
        self.driver = None
        self.connected = False
        
        # Try the given URI first, then fall back to localhost if it's a Docker IP
        uris_to_try = [uri]
        if "172." in uri or "10." in uri or "192." in uri:
            uris_to_try.append("bolt://localhost:7687")
        
        for try_uri in uris_to_try:
            try:
                self.driver = GraphDatabase.driver(
                    try_uri,
                    auth=(user, password),
                )
                self.driver.verify_connectivity()
                self.connected = True
                print(f"Connected to Neo4j at {try_uri}")
                break
            except Exception as e:
                print(f"Warning: Could not connect to Neo4j at {try_uri}: {e}")
                if self.driver:
                    try:
                        self.driver.close()
                    except Exception:
                        pass
                    self.driver = None
        
        if not self.connected:
            print("Continuing without database connectivity")
    
    def close(self):
        if self.driver:
            self.driver.close()
    
    def create_constraints(self):
        """Create database constraints and indexes"""
        if not self.connected:
            print("Warning: Not connected to database, skipping constraint creation")
            return
            
        try:
            with self.driver.session() as session:
                # Create uniqueness constraints
                session.run("""
                    CREATE CONSTRAINT molecule_smiles IF NOT EXISTS
                    FOR (m:Molecule) REQUIRE m.smiles IS UNIQUE
                """)
                
                session.run("""
                    CREATE CONSTRAINT reaction_id IF NOT EXISTS
                    FOR (r:Reaction) REQUIRE r.reaction_id IS UNIQUE
                """)
                
                # Create indexes for fast lookup
                session.run("""
                    CREATE INDEX molecule_inchikey IF NOT EXISTS
                    FOR (m:Molecule) ON (m.inchikey)
                """)
                
                session.run("""
                    CREATE INDEX reaction_class IF NOT EXISTS
                    FOR (r:Reaction) ON (r.reaction_class)
                """)
        except Exception as e:
            print(f"Warning: Error creating constraints: {e}")
    
    def populate_molecules(self, molecules_df):
        """Populate molecule nodes"""
        if not self.connected:
            print("Warning: Not connected to database, skipping molecule population")
            return
            
        try:
            with self.driver.session() as session:
                for _, mol in molecules_df.iterrows():
                    session.run("""
                        MERGE (m:Molecule {smiles: $smiles})
                        SET m.inchi = $inchi,
                            m.inchikey = $inchikey,
                            m.molecular_weight = $mw,
                            m.formula = $formula,
                            m.fingerprint = $fingerprint
                    """, 
                    smiles=mol['smiles'],
                    inchi=mol['inchi'],
                    inchikey=mol['inchikey'],
                    mw=mol['molecular_weight'],
                    formula=mol['formula'],
                    fingerprint=mol.get('fingerprint', None))
        except Exception as e:
            print(f"Warning: Error populating molecules: {e}")
    
    def populate_reactions(self, reactions_df):
        """Populate reaction nodes and relationships"""
        if not self.connected:
            print("Warning: Not connected to database, skipping reaction population")
            return
            
        try:
            with self.driver.session() as session:
                for _, rxn in reactions_df.iterrows():
                    # Create reaction node with rich metadata
                    session.run("""
                        MERGE (r:Reaction {reaction_id: $rxn_id})
                        SET r.reaction_smiles = $rxn_smiles,
                            r.reaction_name = $rxn_name,
                            r.reaction_type = $rxn_type,
                            r.reaction_class = $rxn_class,
                            r.mechanism_type = $mechanism,
                            r.template_id = $template_id,
                            r.yield = $reaction_yield,
                            r.greenness_score = $greenness,
                            r.temperature_value = $temp_value,
                            r.temperature_units = $temp_units,
                            r.pressure_value = $press_value,
                            r.pressure_units = $press_units,
                            r.condition_text = $condition_text,
                            r.procedure_details = $procedure_details
                    """,
                    rxn_id=rxn['reaction_id'],
                    rxn_smiles=rxn['reaction_smiles'],
                    rxn_name=rxn.get('reaction_name'),
                    rxn_type=rxn.get('reaction_type'),
                    rxn_class=rxn.get('reaction_class'),
                    mechanism=rxn.get('mechanism_type') if not isinstance(rxn.get('mechanism_type'), dict) else rxn.get('mechanism_type', {}).get('mechanism'),
                    template_id=rxn.get('template_id'),
                    reaction_yield=rxn.get('yield'),
                    greenness=rxn.get('greenness_score'),
                    temp_value=rxn.get('temperature', {}).get('value') if isinstance(rxn.get('temperature'), dict) else None,
                    temp_units=rxn.get('temperature', {}).get('units') if isinstance(rxn.get('temperature'), dict) else None,
                    press_value=rxn.get('pressure', {}).get('value') if isinstance(rxn.get('pressure'), dict) else None,
                    press_units=rxn.get('pressure', {}).get('units') if isinstance(rxn.get('pressure'), dict) else None,
                    condition_text=rxn.get('condition_text'),
                    procedure_details=rxn.get('notes', {}).get('procedure_details') if isinstance(rxn.get('notes'), dict) else None)
                    
                    # Link reactants
                    for reactant in rxn['reactants']:
                        session.run("""
                            MATCH (m:Molecule {smiles: $smiles})
                            MATCH (r:Reaction {reaction_id: $rxn_id})
                            MERGE (m)-[:REACTANT_IN]->(r)
                        """,
                        smiles=reactant,
                        rxn_id=rxn['reaction_id'])
                    
                    # Link products
                    for product in rxn.get('products', []):
                        session.run("""
                            MATCH (m:Molecule {smiles: $smiles})
                            MATCH (r:Reaction {reaction_id: $rxn_id})
                            MERGE (m)-[:PRODUCT_OF]->(r)
                        """,
                        smiles=product,
                        rxn_id=rxn['reaction_id'])
                    
                    # Link solvents
                    for solvent in rxn.get('solvents', []):
                        session.run("""
                            MATCH (m:Molecule {smiles: $smiles})
                            MATCH (r:Reaction {reaction_id: $rxn_id})
                            MERGE (m)-[:SOLVENT_IN]->(r)
                        """,
                        smiles=solvent,
                        rxn_id=rxn['reaction_id'])
                    
                    # Link catalysts
                    for catalyst in rxn.get('catalysts', []):
                        session.run("""
                            MATCH (m:Molecule {smiles: $smiles})
                            MATCH (r:Reaction {reaction_id: $rxn_id})
                            MERGE (m)-[:CATALYST_FOR]->(r)
                        """,
                        smiles=catalyst,
                        rxn_id=rxn['reaction_id'])
                        
        except Exception as e:
            print(f"Warning: Error populating reactions: {e}")
    
    def populate_conditions(self, conditions_df):
        """Populate condition nodes"""
        pass
    
    def populate_templates(self, templates_df):
        """Populate template nodes"""
        pass
    
    def create_similarity_edges(self, threshold=0.7):
        """Create similarity edges between molecules using Tanimoto similarity"""
        if not self.connected:
            print("Warning: Not connected to database, skipping similarity edges")
            return

        with self.driver.session() as session:
            # Ensure fingerprints exist
            result = session.run("""
                MATCH (m:Molecule)
                WHERE m.fingerprint IS NOT NULL
                RETURN count(m) AS count
            """)
            mol_count = result.single()["count"]
            if mol_count == 0:
                print("Warning: No molecules with fingerprints found; skipping similarity edges")
                return

            # Manual Jaccard similarity (simplified) without GDS
            session.run("""
                MATCH (m1:Molecule), (m2:Molecule)
                WHERE id(m1) < id(m2)
                  AND m1.fingerprint IS NOT NULL
                  AND m2.fingerprint IS NOT NULL
                WITH m1, m2,
                     m1.fingerprint AS fp1,
                     m2.fingerprint AS fp2
                WITH m1, m2,
                     size([x IN fp1 WHERE x IN fp2]) AS intersection,
                     size(fp1 + [x IN fp2 WHERE NOT x IN fp1]) AS union
                WITH m1, m2,
                     CASE WHEN union > 0 THEN toFloat(intersection) / toFloat(union) ELSE 0.0 END AS similarity
                WHERE similarity >= $threshold
                MERGE (m1)-[:SIMILAR_TO {tanimoto: similarity}]->(m2)
            """, threshold=threshold)