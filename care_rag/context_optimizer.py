# care_rag/context_optimizer.py

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer

class ContextOptimizer:
    """Optimize retrieved evidence for minimal sufficient context"""
    
    def __init__(self, model_name='bert-base-uncased'):
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.model = AutoModel.from_pretrained(model_name)
        
        # Relevance classifier
        self.relevance_head = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 1),
            nn.Sigmoid()
        )
    
    def optimize_context(self, query, evidence_list, max_tokens=2048):
        """Select minimal sufficient evidence"""
        
        # Rank evidence by relevance
        ranked_evidence = self._rank_evidence(query, evidence_list)
        
        # Greedily select evidence until token budget is filled
        selected_evidence = []
        total_tokens = 0
        
        for evidence in ranked_evidence:
            evidence_tokens = self._count_tokens(evidence)
            
            if total_tokens + evidence_tokens <= max_tokens:
                selected_evidence.append(evidence)
                total_tokens += evidence_tokens
            else:
                break
        
        return selected_evidence
    
    def _rank_evidence(self, query, evidence_list):
        """Rank evidence by relevance to query"""
        
        query_encoding = self.tokenizer(
            query,
            return_tensors='pt',
            padding=True,
            truncation=True
        )
        
        with torch.no_grad():
            query_embed = self.model(**query_encoding).last_hidden_state.mean(dim=1)
        
        relevance_scores = []
        
        for evidence in evidence_list:
            evidence_text = self._evidence_to_text(evidence)
            evidence_encoding = self.tokenizer(
                evidence_text,
                return_tensors='pt',
                padding=True,
                truncation=True
            )
            
            with torch.no_grad():
                evidence_embed = self.model(**evidence_encoding).last_hidden_state.mean(dim=1)
                
                # Compute relevance score
                combined = torch.cat([query_embed, evidence_embed], dim=1)
                relevance = self.relevance_head(combined).item()
            
            relevance_scores.append((evidence, relevance))
        
        # Sort by relevance
        relevance_scores.sort(key=lambda x: x[1], reverse=True)
        
        return [evidence for evidence, _ in relevance_scores]
    
    def _evidence_to_text(self, evidence):
        """Convert evidence dict to text"""
        # Format evidence for encoding
        text = f"Reaction: {evidence.get('reaction', {}).get('reaction_smiles', '')}"
        if 'conditions' in evidence:
            text += f" Conditions: {evidence['conditions']}"
        return text
    
    def _count_tokens(self, evidence):
        """Count tokens in evidence"""
        text = self._evidence_to_text(evidence)
        tokens = self.tokenizer(text, return_tensors='pt')
        return len(tokens['input_ids'][0])