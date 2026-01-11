# training/prepare_dataset.py

from datasets import load_dataset, Dataset
import pandas as pd
from typing import List, Dict

class ChemDatasetPreparator:
    """Prepare training data for chemistry LLM fine-tuning"""
    
    def __init__(self):
        pass
    
    def load_chemistryqa(self):
        """Load ChemistryQA dataset"""
        # This is a placeholder - actual dataset would need to be obtained
        dataset = load_dataset("chemistry_qa")
        return dataset
    
    def create_reaction_qa_pairs(self, reactions_df):
        """Create QA pairs from reaction data"""
        
        qa_pairs = []
        
        for _, rxn in reactions_df.iterrows():
            # Forward prediction question
            q1 = f"What is the product when {rxn['reactants'][0]} reacts under {rxn['conditions']}?"
            a1 = f"The product is {rxn['products'][0]} with a yield of {rxn['yield']}%."
            qa_pairs.append({'question': q1, 'answer': a1})
            
            # Condition optimization question
            q2 = f"How can I optimize the synthesis of {rxn['products'][0]} from {rxn['reactants'][0]}?"
            a2 = f"Use {rxn['conditions']} with {rxn['catalyst']} catalyst. This gives {rxn['yield']}% yield."
            qa_pairs.append({'question': q2, 'answer': a2})
            
            # Mechanism question
            if 'mechanism' in rxn:
                q3 = f"What is the mechanism for the conversion of {rxn['reactants'][0]} to {rxn['products'][0]}?"
                a3 = f"This reaction proceeds via {rxn['mechanism']} mechanism."
                qa_pairs.append({'question': q3, 'answer': a3})
        
        return Dataset.from_pandas(pd.DataFrame(qa_pairs))
    
    def format_for_llama(self, dataset):
        """Format dataset for LLaMA training"""
        
        def format_example(example):
            prompt = f"<s>[INST] {example['question']} [/INST] {example['answer']} </s>"
            return {'text': prompt}
        
        formatted = dataset.map(format_example)
        return formatted