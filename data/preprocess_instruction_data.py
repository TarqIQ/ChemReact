#!/usr/bin/env python3
"""
Instruction Data Preprocessing Script
This script formats all datasets into instruction templates as specified in Phase 2.
"""

import json
import os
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