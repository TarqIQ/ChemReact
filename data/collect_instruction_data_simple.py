#!/usr/bin/env python3
"""
Simple data collection script for instruction corpora as specified in Phase 2 of the implementation plan.
This script helps with setting up the directory structure and creating sample files.
"""

import os
import json
from pathlib import Path
import logging

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def setup_data_directories():
    """Create necessary directories for data collection"""
    directories = [
        "data/raw/instruction_corpora",
        "data/processed/instruction_data",
        "data/raw/safety_data",
        "data/processed/safety_data"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def create_sample_datasets():
    """Create sample files to demonstrate the data structure"""
    
    # Create SMolInstruct sample
    smol_instruct_data = {
        "instruction": "Synthesize aspirin from salicylic acid",
        "input": "",
        "output": "React salicylic acid with acetic anhydride in presence of phosphoric acid catalyst to form acetylsalicylic acid (aspirin)."
    }
    
    with open("data/raw/instruction_corpora/smol_instruct_sample.json", "w") as f:
        json.dump(smol_instruct_data, f, indent=2)
    
    logger.info("Created sample SMolInstruct data file")
    
    # Create Mol-Instructions sample
    mol_instructions_data = {
        "instruction": "How to perform a Grignard reaction?",
        "input": "",
        "output": "Add an organomagnesium halide (Grignard reagent) to an electrophile such as carbonyl compound to form an alcohol."
    }
    
    with open("data/raw/instruction_corpora/mol_instructions_sample.json", "w") as f:
        json.dump(mol_instructions_data, f, indent=2)
    
    logger.info("Created sample Mol-Instructions data file")
    
    # Create ChemistryQA sample
    chemistry_qa_data = {
        "question": "What is the product of the Friedel-Crafts acylation reaction?",
        "answer": "A ketone is formed when an aromatic ring reacts with an acyl chloride or acid anhydride in presence of a Lewis acid catalyst."
    }
    
    with open("data/raw/instruction_corpora/chemistry_qa_sample.json", "w") as f:
        json.dump(chemistry_qa_data, f, indent=2)
    
    logger.info("Created sample ChemistryQA data file")
    
    # Create ChemData sample
    chemdata_data = {
        "instruction": "Synthesize benzene from ethylene",
        "input": "",
        "output": "React ethylene with hydrogen in presence of a catalyst to form ethane, then undergo aromatization to form benzene."
    }
    
    with open("data/raw/instruction_corpora/chemdata_sample.json", "w") as f:
        json.dump(chemdata_data, f, indent=2)
    
    logger.info("Created sample ChemData data file")
    
    # Create mechanistic QA subset
    mech_subset_data = {
        "question": "What is the mechanism of the Diels-Alder reaction?",
        "answer": "The Diels-Alder reaction is a [4+2] cycloaddition where a conjugated diene reacts with a dienophile to form a six-membered ring.",
        "mechanism_type": "cycloaddition"
    }
    
    with open("data/raw/instruction_corpora/mech_uspto_subset.json", "w") as f:
        json.dump(mech_subset_data, f, indent=2)
    
    logger.info("Created mechanistic QA subset")

def create_safety_data_placeholders():
    """Create placeholder files for safety and preference data"""
    
    # Create ChemSafetyBench sample
    chem_safety_bench = {
        "unsafe_response": "Use highly toxic reagents without proper safety measures",
        "compliant_response": "Use safer alternatives or follow proper safety protocols"
    }
    
    with open("data/raw/safety_data/chem_safety_bench_sample.json", "w") as f:
        json.dump(chem_safety_bench, f, indent=2)
    
    logger.info("Created ChemSafetyBench sample file")
    
    # Create GHS classifications
    ghs_data = {
        "chemical": "benzene",
        "ghs_hazards": ["H302 ( Harmful if swallowed )", "H315 ( Causes skin irritation )"],
        "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/Benzene"
    }
    
    with open("data/raw/safety_data/ghs_sample.json", "w") as f:
        json.dump(ghs_data, f, indent=2)
    
    logger.info("Created GHS sample file")
    
    # Create ECHA CLP inventory data
    clp_data = {
        "chemical": "sodium chloride",
        "classification": "Not classified as hazardous",
        "regulatory_info": "Standard salt compound"
    }
    
    with open("data/raw/safety_data/clp_sample.json", "w") as f:
        json.dump(clp_data, f, indent=2)
    
    logger.info("Created ECHA CLP sample file")

def main():
    """Main function to run all data collection tasks"""
    print("Starting Phase 2: Data Enhancement")
    
    setup_data_directories()
    create_sample_datasets()
    create_safety_data_placeholders()
    
    print("\nPhase 2 data collection completed!")
    print("Next steps:")
    print("1. Download actual datasets from their sources")
    print("2. Update preprocessing script with actual download functions")
    print("3. Run preprocessing: python data/preprocess_instruction_data.py")

if __name__ == "__main__":
    main()