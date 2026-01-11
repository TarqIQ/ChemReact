# chemreact_system.py

from care_rag.query_processor import ChemicalQueryProcessor
from care_rag.retrieval_engine import ChemReactRetrieval
from care_rag.context_optimizer import ContextOptimizer
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

class ChemReact:
    """Complete ChemReact system integrating all components"""
    
    def __init__(
        self,
        chemllm_path="chemllm_finetuned",
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="password"
    ):
        # Initialize components
        self.query_processor = ChemicalQueryProcessor()
        self.retrieval_engine = ChemReactRetrieval(neo4j_uri, neo4j_user, neo4j_password)
        self.context_optimizer = ContextOptimizer()
        
        # Load fine-tuned ChemLLM
        self.tokenizer = AutoTokenizer.from_pretrained(chemllm_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            chemllm_path,
            device_map="auto",
            torch_dtype=torch.float16
        )
    
    def process_query(self, query_text, max_evidence=5):
        """Process a chemical synthesis query end-to-end"""
        
        # Step 1: Parse query
        parsed_query = self.query_processor.parse_query(query_text)
        
        # Step 2: Retrieve evidence from KG
        evidence = self.retrieval_engine.retrieve_evidence(
            parsed_query,
            k=max_evidence
        )
        
        # Step 3: Optimize context
        optimized_context = self.context_optimizer.optimize_context(
            query_text,
            evidence,
            max_tokens=2048
        )
        
        # Step 4: Construct prompt with evidence
        prompt = self._construct_prompt(query_text, optimized_context)
        
        # Step 5: Generate response
        response = self._generate_response(prompt)
        
        return {
            'query': query_text,
            'parsed_query': parsed_query,
            'evidence': optimized_context,
            'response': response
        }
    
    def _construct_prompt(self, query, evidence):
        """Construct prompt with retrieved evidence"""
        
        evidence_text = "Evidence from ChemReact-KG:\n"
        for i, ev in enumerate(evidence, 1):
            evidence_text += f"\n{i}. {self._format_evidence(ev)}"
        
        prompt = f"""<s>[INST] Based on the following chemical knowledge:

{evidence_text}

Answer this question: {query}

Provide a detailed, mechanistically grounded answer with experimental recommendations.
[/INST]"""
        
        return prompt
    
    def _format_evidence(self, evidence):
        """Format evidence for prompt"""
        
        if 'reaction' in evidence:
            rxn = evidence['reaction']
            text = f"Reaction: {rxn.get('reaction_smiles', 'N/A')}"
            
            if 'conditions' in evidence:
                cond = evidence['conditions']
                text += f" | Conditions: {cond}"
            
            if 'yield' in evidence:
                text += f" | Yield: {evidence['yield']}%"
            
            return text
        
        return str(evidence)
    
    def _generate_response(self, prompt):
        """Generate response using ChemLLM"""
        
        inputs = self.tokenizer(prompt, return_tensors='pt').to(self.model.device)
        
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=512,
                temperature=0.7,
                top_p=0.9,
                do_sample=True
            )
        
        response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        
        # Extract answer (remove prompt)
        answer = response.split('[/INST]')[-1].strip()
        
        return answer

# Example usage
if __name__ == '__main__':
    chemreact = ChemReact()
    
    query = "How can I synthesize aspirin from salicylic acid using green chemistry principles?"
    
    result = chemreact.process_query(query)
    
    print(f"Query: {result['query']}")
    print(f"\nEvidence Retrieved: {len(result['evidence'])} items")
    print(f"\nResponse:\n{result['response']}")