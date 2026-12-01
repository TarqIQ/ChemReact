#!/usr/bin/env python3
"""
Data collection script for instruction corpora as specified in Phase 2 of the implementation plan.
This script helps with collecting and preparing the datasets mentioned:
- SMolInstruct (~3.3M samples)
- Mol-Instructions (~2M samples) 
- ChemistryQA (~4,500 Q) from GitHub
- ChemData (ChemLLM) (~7M samples)
- mechanistic QA subset from mech-USPTO-31K data
"""

import os
import json
import requests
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
        "data/cache"
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
        logger.info(f"Created directory: {directory}")

def download_smol_instruct():
    """Download SMolInstruct dataset (~3.3M samples)"""
    logger.info("Downloading SMolInstruct dataset...")
    
    # This is a placeholder - in practice, you'd need to implement the actual download
    # based on where the dataset is hosted
    dataset_url = "https://huggingface.co/datasets/SMolInstruct"
    logger.info(f"SMolInstruct can be downloaded from: {dataset_url}")
    
    # Create a placeholder file for demonstration
    sample_data = {
        "instruction": "Synthesize aspirin from salicylic acid",
        "input": "",
        "output": "React salicylic acid with acetic anhydride in presence of phosphoric acid catalyst to form acetylsalicylic acid (aspirin)."
    }
    
    with open("data/raw/instruction_corpora/smol_instruct_sample.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    logger.info("Created sample SMolInstruct data file")

def download_mol_instructions():
    """Download Mol-Instructions dataset (~2M samples)"""
    logger.info("Downloading Mol-Instructions dataset...")
    
    # This is a placeholder - in practice, you'd need to implement the actual download
    dataset_url = "https://huggingface.co/datasets/Mol-Instructions"
    logger.info(f"Mol-Instructions can be downloaded from: {dataset_url}")
    
    # Create a placeholder file for demonstration
    sample_data = {
        "instruction": "How to perform a Grignard reaction?",
        "input": "",
        "output": "Add an organomagnesium halide (Grignard reagent) to an electrophile such as carbonyl compound to form an alcohol."
    }
    
    with open("data/raw/instruction_corpora/mol_instructions_sample.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    logger.info("Created sample Mol-Instructions data file")

def download_chemistry_qa():
    """Download ChemistryQA dataset (~4,500 Q) from GitHub"""
    logger.info("Downloading ChemistryQA dataset...")
    
    # This is a placeholder - in practice, you'd need to implement the actual download
    dataset_url = "https://github.com/ChemistryQA/ChemistryQA"
    logger.info(f"ChemistryQA can be downloaded from: {dataset_url}")
    
    # Create a placeholder file for demonstration
    sample_data = {
        "question": "What is the product of the Friedel-Crafts acylation reaction?",
        "answer": "A ketone is formed when an aromatic ring reacts with an acyl chloride or acid anhydride in presence of a Lewis acid catalyst."
    }
    
    with open("data/raw/instruction_corpora/chemistry_qa_sample.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    logger.info("Created sample ChemistryQA data file")

def download_chemdata():
    """Download ChemData (ChemLLM) dataset (~7M samples)"""
    logger.info("Downloading ChemData (ChemLLM) dataset...")
    
    # This is a placeholder - in practice, you'd need to implement the actual download
    dataset_url = "https://huggingface.co/datasets/ChemData"
    logger.info(f"ChemData can be downloaded from: {dataset_url}")
    
    # Create a placeholder file for demonstration
    sample_data = {
        "instruction": "Synthesize benzene from ethylene",
        "input": "",
        "output": "React ethylene with hydrogen in presence of a catalyst to form ethane, then undergo aromatization to form benzene."
    }
    
    with open("data/raw/instruction_corpora/chemdata_sample.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    logger.info("Created sample ChemData data file")

def create_mechanistic_subset():
    """Create mechanistic QA subset from mech-USPTO-31K data"""
    logger.info("Creating mechanistic QA subset from mech-USPTO-31K...")
    
    # This is a placeholder - in practice, you'd need to implement the actual processing
    sample_data = {
        "question": "What is the mechanism of the Diels-Alder reaction?",
        "answer": "The Diels-Alder reaction is a [4+2] cycloaddition where a conjugated diene reacts with a dienophile to form a six-membered ring.",
        "mechanism_type": "cycloaddition"
    }
    
    with open("data/raw/instruction_corpora/mech_uspto_subset.json", "w") as f:
        json.dump(sample_data, f, indent=2)
    
    logger.info("Created mechanistic QA subset")

def create_data_preprocessing_script():
    """Create a script to preprocess all datasets into instruction templates"""
    preprocessing_script = '''#!/usr/bin/env python3
"""
Instruction Data Preprocessing Script
This script formats all datasets into instruction templates as specified in Phase 2.
"""

import json
import pandas as pd
from pathlib import Path

def format_dataset(input_file, output_file, format_func):
    """Format a dataset with a specific function"""
    with open(input_file, 'r') as f:
        data = json.load(f)
    
    formatted_data = []
    
    if isinstance(data, list):
        # Handle list of examples
        for item in data:
            formatted_item = format_func(item)
            if formatted_item:
                formatted_data.append(formatted_item)
    else:
        # Handle single example
        formatted_item = format_func(data)
        if formatted_item:
            formatted_data.append(formatted_item)
    
    with open(output_file, 'w') as f:
        json.dump(formatted_data, f, indent=2)
    
    print(f"Formatted {len(formatted_data)} examples from {input_file}")

def standard_format(item):
    """Standard format for instruction data"""
    return {
        "instruction": item.get("instruction", item.get("question", "")),
        "input": item.get("input", ""),
        "output": item.get("output", item.get("answer", ""))
    }

def chemqa_format(item):
    """Format for ChemistryQA dataset"""
    return {
        "instruction": "Answer the following chemistry question: " + item["question"],
        "input": "",
        "output": item["answer"]
    }

def main():
    print("Starting instruction data preprocessing...")
    
    # Process all datasets
    datasets = [
        ("data/raw/instruction_corpora/smol_instruct_sample.json", "data/processed/instruction_data/smol_instruct_formatted.json", standard_format),
        ("data/raw/instruction_corpora/mol_instructions_sample.json", "data/processed/instruction_data/mol_instructions_formatted.json", standard_format),
        ("data/raw/instruction_corpora/chemistry_qa_sample.json", "data/processed/instruction_data/chemistry_qa_formatted.json", chemqa_format),
        ("data/raw/instruction_corpora/chemdata_sample.json", "data/processed/instruction_data/chemdata_formatted.json", standard_format),
        ("data/raw/instruction_corpora/mech_uspto_subset.json", "data/processed/instruction_data/mech_uspto_formatted.json", standard_format)
    ]
    
    for input_file, output_file, format_func in datasets:
        if Path(input_file).exists():
            format_dataset(input_file, output_file, format_func)
            print(f"✓ Processed {input_file}")
        else:
            print(f"⚠ File not found: {input_file}")

if __name__ == "__main__":
    main()
'''
    
    with open("data/preprocess_instruction_data.py", "w") as f:
        f.write(preprocessing_script)
    
    logger.info("Created data preprocessing script")
    
    with open("data/preprocess_instruction_data.py", "w") as f:
        f.write(preprocessing_script)
    
    logger.info("Created data preprocessing script")

def create_safety_preference_data():
    """Set up safety and preference data collection"""
    logger.info("Setting up safety and preference data...")
    
    # Create placeholder for ChemSafetyBench data
    chem_safety_bench = {
        "unsafe_response": "Use highly toxic reagents without proper safety measures",
        "compliant_response": "Use safer alternatives or follow proper safety protocols"
    }
    
    with open("data/raw/safety_data/chem_safety_bench_sample.json", "w") as f:
        json.dump(chem_safety_bench, f, indent=2)
    
    # Create placeholder for GHS classifications
    ghs_data = {
        "chemical": "benzene",
        "ghs_hazards": ["H302 ( Harmful if swallowed )", "H315 ( Causes skin irritation )"],
        "pubchem_url": "https://pubchem.ncbi.nlm.nih.gov/compound/Benzene"
    }
    
    with open("data/raw/safety_data/ghs_sample.json", "w") as f:
        json.dump(ghs_data, f, indent=2)
    
    # Create placeholder for ECHA CLP inventory data
    clp_data = {
        "chemical": "sodium chloride",
        "classification": "Not classified as hazardous",
        "regulatory_info": "Standard salt compound"
    }
    
    with open("data/raw/safety_data/clp_sample.json", "w") as f:
        json.dump(clp_data, f, indent=2)
    
    logger.info("Created safety and preference data placeholders")

def main():
    """Main function to run all data collection tasks"""
    print("Starting Phase 2: Data Enhancement")
    
    setup_data_directories()
    download_smol_instruct()
    download_mol_instructions()
    download_chemistry_qa()
    download_chemdata()
    create_mechanistic_subset()
    create_data_preprocessing_script()
    create_safety_preference_data()
    
    print("\nPhase 2 data collection completed!")
    print("Next steps:")
    print("1. Download actual datasets from their sources")
    print("2. Run preprocessing: python data/preprocess_instruction_data.py")
    print("3. Create safety preference pairs (unsafe-compliant response, safety-flagged response)")

if __name__ == "__main__":
    main()