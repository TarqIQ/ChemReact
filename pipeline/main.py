# pipeline/main.py

import logging
import json
from pathlib import Path
import pandas as pd

from data_extraction import DataExtractor
from molecule_standardization import MoleculeStandardizer
from atom_mapping import AtomMapper
from mechanism_classification import MechanismClassifier
from condition_annotation import ConditionAnnotator
from property_scoring import PropertyScorer
from graph_population import GraphPopulator

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def build_chemreact_kg(batch_size=1000, molecules_batch_size=500, reactions_batch_size=100):
    """
    Complete pipeline to build ChemReact-KG with batching support.
    
    Args:
        batch_size: Number of reactions to extract/process per iteration (0 = no limit)
        molecules_batch_size: Number of molecules to standardize per batch
        reactions_batch_size: Number of reactions to write to Neo4j per batch
    """
    
    logger.info("Starting ChemReact-KG construction pipeline")
    
    # Initialize components with parallel workers
    extractor = DataExtractor()
    standardizer = MoleculeStandardizer(n_jobs=4)
    mapper = AtomMapper(n_jobs=4)
    classifier = MechanismClassifier()
    annotator = ConditionAnnotator()
    scorer = PropertyScorer()
    populator = GraphPopulator(
        uri="bolt://localhost:7687",
        user="neo4j",
        password="password"
    )
    populator.create_constraints()  # Create once at start
    
    # Track total processed
    total_reactions = 0
    total_molecules = set()
    all_templates = {}
    
    # Phase 1: Extract and process in batches
    logger.info("Phase 1: Extracting and processing data in batches")
    
    iteration = 0
    while True:
        iteration += 1
        logger.info(f"  Batch iteration {iteration}")
        
        # Extract reactions for this batch
        ord_reactions = extractor.extract_from_ord(limit=batch_size if batch_size > 0 else None)
        rxno_reactions = extractor.extract_from_rxno()
        chemspider_reactions = extractor.extract_from_chemspider()
        orgsyn_reactions = extractor.extract_from_organic_syntheses()
        
        batch_reactions = pd.concat([
            ord_reactions, rxno_reactions, chemspider_reactions, orgsyn_reactions
        ], ignore_index=True)
        
        if len(batch_reactions) == 0:
            logger.info("  No more reactions to extract. Ending batch loop.")
            break
        
        total_reactions += len(batch_reactions)
        logger.info(f"  Extracted {len(batch_reactions)} reactions (total: {total_reactions})")
        
        # Phase 2: Standardize molecules in this batch
        logger.info(f"  Phase 2: Standardizing molecules")
        batch_smiles = []
        for _, rxn in batch_reactions.iterrows():
            batch_smiles.extend(rxn['reactants'] + rxn['products'])
            batch_smiles.extend(rxn.get('solvents', []) or [])
            batch_smiles.extend(rxn.get('catalysts', []) or [])
            if 'reagents' in rxn and rxn['reagents']:
                for item in rxn['reagents']:
                    if isinstance(item, (list, tuple)) and len(item) > 0:
                        batch_smiles.append(item[0])
        
        batch_smiles = list(set(batch_smiles))
        canonical_smiles = standardizer.standardize_smiles_batch(batch_smiles)
        canonical_smiles = [s for s in canonical_smiles if s]
        properties_list = standardizer.compute_properties_batch(canonical_smiles)
        
        batch_molecules = pd.DataFrame([
            {'smiles': s, **p}
            for s, p in zip(canonical_smiles, properties_list)
            if p is not None
        ])
        
        # Track unique molecules globally
        for _, mol in batch_molecules.iterrows():
            total_molecules.add(mol['smiles'])
        
        logger.info(f"  Standardized {len(batch_molecules)} molecules (total unique: {len(total_molecules)})")
        
        # Write molecules to Neo4j in smaller sub-batches
        for i in range(0, len(batch_molecules), molecules_batch_size):
            mol_subbatch = batch_molecules.iloc[i:i+molecules_batch_size]
            populator.populate_molecules(mol_subbatch)
            if i > 0:
                logger.info(f"    Wrote {min(i + molecules_batch_size, len(batch_molecules))}/{len(batch_molecules)} molecules")
        
        # Phase 3: Atom mapping and template extraction
        logger.info(f"  Phase 3: Atom mapping and template extraction")
        reaction_smiles_list = batch_reactions['reaction_smiles'].tolist()
        map_batch_size = 50
        
        batch_mapped_reactions = []
        
        for i in range(0, len(reaction_smiles_list), map_batch_size):
            subbatch = reaction_smiles_list[i:i+map_batch_size]
            mappings = mapper.map_reactions_batch(subbatch)
            
            for rxn_idx, mapping in enumerate(mappings):
                if not mapping:
                    continue
                
                template = mapper.extract_template(mapping['mapped_smiles'])
                rxn = batch_reactions.iloc[i + rxn_idx].copy()
                rxn['mapped_smiles'] = mapping['mapped_smiles']
                
                if template:
                    template_id = template['template']
                    if template_id not in all_templates:
                        all_templates[template_id] = {
                            'template': template['template'],
                            'retro_template': template['retro_template'],
                            'frequency': 0
                        }
                    all_templates[template_id]['frequency'] += 1
                    rxn['template_id'] = template_id
                else:
                    rxn['template_id'] = None
                
                batch_mapped_reactions.append(rxn)
        
        logger.info(f"  Mapped {len(batch_mapped_reactions)} reactions")
        
        # Phase 4-6: Classification, conditions, scoring
        batch_mapped_df = pd.DataFrame(batch_mapped_reactions) if batch_mapped_reactions else pd.DataFrame()
        
        if len(batch_mapped_df) > 0:
            # Mechanism classification
            if 'mechanism_type' not in batch_mapped_df.columns:
                batch_mapped_df['mechanism_type'] = None
            if 'mechanism_confidence' not in batch_mapped_df.columns:
                batch_mapped_df['mechanism_confidence'] = None
            
            for idx, rxn in batch_mapped_df.iterrows():
                mechanism = classifier.classify_mechanism(
                    rxn['reaction_smiles'], rxn.get('mapped_smiles')
                )
                if isinstance(mechanism, dict):
                    batch_mapped_df.at[idx, 'mechanism_type'] = mechanism.get('mechanism')
                    batch_mapped_df.at[idx, 'mechanism_confidence'] = mechanism.get('confidence')
                else:
                    batch_mapped_df.at[idx, 'mechanism_type'] = mechanism
            
            # Condition annotation
            if 'greenness_score' not in batch_mapped_df.columns:
                batch_mapped_df['greenness_score'] = None
            
            for idx, rxn in batch_mapped_df.iterrows():
                greenness = scorer.compute_greenness_score(rxn.to_dict())
                batch_mapped_df.at[idx, 'greenness_score'] = greenness
        
        # Phase 7: Write reactions to Neo4j in batches
        logger.info(f"  Phase 7: Writing {len(batch_mapped_df)} reactions to Neo4j")
        for i in range(0, len(batch_mapped_df), reactions_batch_size):
            rxn_subbatch = batch_mapped_df.iloc[i:i+reactions_batch_size]
            populator.populate_reactions(rxn_subbatch)
            if i > 0:
                logger.info(f"    Wrote {min(i + reactions_batch_size, len(batch_mapped_df))}/{len(batch_mapped_df)} reactions")
        
        # Break if batch_size is 0 (process everything in one iteration)
        if batch_size <= 0:
            logger.info("Processing complete (batch_size=0, all data processed).")
            break
    
    # Final: create similarity edges once
    logger.info("Creating similarity edges")
    populator.create_similarity_edges(threshold=0.7)
    
    # Write templates
    if all_templates:
        templates_df = pd.DataFrame.from_dict(all_templates, orient='index').reset_index()
        templates_df.columns = ['template_id'] + list(templates_df.columns[1:])
        templates_df.to_csv('output/templates.csv', index=False)
        logger.info(f"Extracted {len(templates_df)} unique templates")
    
    populator.close()
    logger.info("ChemReact-KG construction complete!")
    
    return {
        'total_reactions': total_reactions,
        'total_molecules': len(total_molecules),
        'total_templates': len(all_templates)
    }

if __name__ == '__main__':
    # batch_size=1000: Process 1000 reactions per iteration
    # batch_size=0: Process all data in one iteration
    stats = build_chemreact_kg(batch_size=1000, molecules_batch_size=500, reactions_batch_size=100)
    print(f"KG Statistics: {stats}")