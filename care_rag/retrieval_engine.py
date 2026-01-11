# care_rag/retrieval_engine.py

from neo4j import GraphDatabase
from typing import List, Dict
import numpy as np
from sentence_transformers import SentenceTransformer

class ChemReactRetrieval:
    """CARE-RAG retrieval engine for chemical knowledge"""
    
    def __init__(self, neo4j_uri, user, password):
        self.driver = GraphDatabase.driver(neo4j_uri, auth=(user, password))
        self.embedder = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
        
    def retrieve_evidence(self, query_data, k=5):
        """Retrieve relevant reaction evidence from KG"""
        
        query_type = query_data['query_type']
        
        if query_type == 'forward_prediction':
            return self._retrieve_forward_precedents(query_data, k)
        elif query_type == 'retrosynthesis':
            return self._retrieve_retro_precedents(query_data, k)
        elif query_type == 'condition_optimization':
            return self._retrieve_condition_variations(query_data, k)
        elif query_type == 'mechanism':
            return self._retrieve_mechanism_pathways(query_data, k)
        else:
            return self._retrieve_similar_reactions(query_data, k)
    
    def _retrieve_forward_precedents(self, query_data, k):
        """Retrieve similar reactions with same reactants"""
        
        reactant_smiles = query_data['molecules'][0]['smiles']
        
        with self.driver.session() as session:
            result = session.run("""
                MATCH (m:Molecule {smiles: $smiles})-[:REACTANT_IN]->(r:Reaction)
                MATCH (r)-[:USES_CONDITION]->(c:Condition)
                MATCH (r)-[:HAS_MECHANISM]->(mech:Mechanism)
                MATCH (p:Molecule)-[:PRODUCT_OF]->(r)
                RETURN r, c, mech, collect(p.smiles) as products
                ORDER BY r.yield DESC
                LIMIT $k
            """, smiles=reactant_smiles, k=k)
            
            evidence = []
            for record in result:
                evidence.append({
                    'reaction': record['r'],
                    'conditions': record['c'],
                    'mechanism': record['mech'],
                    'products': record['products']
                })
            
            return evidence
    
    def _retrieve_retro_precedents(self, query_data, k):
        """Retrieve retrosynthetic disconnection strategies"""
        
        product_smiles = query_data['molecules'][0]['smiles']
        
        with self.driver.session() as session:
            # Find reactions producing similar products
            result = session.run("""
                MATCH (target:Molecule {smiles: $smiles})
                MATCH (similar:Molecule)-[:SIMILAR_TO {tanimoto: >0.7}]-(target)
                MATCH (similar)-[:PRODUCT_OF]->(r:Reaction)
                MATCH (r)-[:MATCHES_TEMPLATE]->(t:Template)
                MATCH (reactant:Molecule)-[:REACTANT_IN]->(r)
                RETURN r, t, collect(reactant.smiles) as reactants
                ORDER BY r.yield DESC
                LIMIT $k
            """, smiles=product_smiles, k=k)
            
            evidence = []
            for record in result:
                evidence.append({
                    'reaction': record['r'],
                    'template': record['t'],
                    'reactants': record['reactants']
                })
            
            return evidence
    
    def _retrieve_condition_variations(self, query_data, k):
        """Retrieve alternative reaction conditions"""
        
        reaction_class = query_data.get('reaction_class', None)
        
        with self.driver.session() as session:
            result = session.run("""
                MATCH (r:Reaction {reaction_class: $rxn_class})
                MATCH (r)-[:USES_CONDITION]->(c:Condition)
                RETURN r, c, r.yield as yield, r.greenness_score as greenness
                ORDER BY greenness DESC, yield DESC
                LIMIT $k
            """, rxn_class=reaction_class, k=k)
            
            evidence = []
            for record in result:
                evidence.append({
                    'reaction': record['r'],
                    'conditions': record['c'],
                    'yield': record['yield'],
                    'greenness': record['greenness']
                })
            
            return evidence
    
    def _retrieve_mechanism_pathways(self, query_data, k):
        """Retrieve mechanistic pathways"""
        
        reaction_id = query_data.get('reaction_id', None)
        
        with self.driver.session() as session:
            result = session.run("""
                MATCH (r:Reaction {reaction_id: $rxn_id})
                MATCH (r)-[:HAS_MECHANISM]->(m:Mechanism)
                MATCH (m)-[:INCLUDES_STEP]->(step:Mechanism)
                RETURN m, collect(step) as steps
            """, rxn_id=reaction_id)
            
            evidence = []
            for record in result:
                evidence.append({
                    'mechanism': record['m'],
                    'steps': record['steps']
                })
            
            return evidence
    
    def _retrieve_similar_reactions(self, query_data, k):
        """General similarity-based retrieval"""
        
        query_text = query_data['original_text']
        query_embedding = self.embedder.encode(query_text)
        
        # Retrieve reactions and compute semantic similarity
        # This is a simplified version
        
        with self.driver.session() as session:
            result = session.run("""
                MATCH (r:Reaction)
                RETURN r
                LIMIT 100
            """)
            
            reactions = [record['r'] for record in result]
        
        # Compute similarity scores
        similarities = []
        for rxn in reactions:
            rxn_text = f"{rxn['reaction_smiles']} {rxn['reaction_class']}"
            rxn_embedding = self.embedder.encode(rxn_text)
            
            similarity = np.dot(query_embedding, rxn_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(rxn_embedding)
            )
            similarities.append((rxn, similarity))
        
        # Sort by similarity
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return [rxn for rxn, _ in similarities[:k]]