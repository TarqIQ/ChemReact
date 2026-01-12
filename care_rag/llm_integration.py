#!/usr/bin/env python3
"""
ChemReact LLM Integration
Pipes CARE-RAG evidence to LLM for synthesis planning and reaction optimization

This implements the complete flow from Chapter 6:
Query → CARE-RAG → LLM → Response
"""

import os
import json
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass

# Import CARE-RAG
from chemreact_care_rag import CARERAGEngine, RetrievalResult, Evidence

# LLM integrations
try:
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    print("WARNING: transformers not installed. Install with: pip install transformers torch")
    TRANSFORMERS_AVAILABLE = False

try:
    import openai
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ChemReactResponse:
    """Complete response from ChemReact system"""
    query: str
    query_type: str
    evidence_count: int
    confidence: float
    answer: str
    evidence_used: List[Evidence]
    reasoning: Optional[str] = None


class LLMInterface:
    """
    Base interface for LLM integration
    Supports multiple LLM backends
    """
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        raise NotImplementedError


class LocalLLM(LLMInterface):
    """
    Local LLM using transformers
    Can use fine-tuned ChemLLM or base LLaMA
    """
    
    def __init__(self, model_path: str = "meta-llama/Llama-3-7B-Instruct"):
        if not TRANSFORMERS_AVAILABLE:
            raise ImportError("transformers not installed")
        
        logger.info(f"Loading local LLM: {model_path}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            device_map="auto",
            torch_dtype=torch.float16,
            load_in_8bit=True  # Use 8-bit for efficiency
        )
        
        self.pipeline = pipeline(
            "text-generation",
            model=self.model,
            tokenizer=self.tokenizer,
            max_new_tokens=512,
            temperature=0.7,
            do_sample=True
        )
        
        logger.info("Local LLM loaded successfully")
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate response using local LLM"""
        
        # Format prompt for LLaMA
        formatted_prompt = f"""<|begin_of_text|><|start_header_id|>system<|end_header_id|>

You are ChemReact, an AI assistant specialized in chemical synthesis and reaction optimization. You provide accurate, evidence-based answers grounded in chemical knowledge graphs.

Always:
- Base answers on the provided evidence
- Explain reasoning clearly
- Include specific conditions (solvents, temperature, catalysts)
- Mention yields and greenness scores when available
- Cite evidence by number

<|eot_id|><|start_header_id|>user<|end_header_id|>

{prompt}

<|eot_id|><|start_header_id|>assistant<|end_header_id|>

"""
        
        result = self.pipeline(formatted_prompt, max_new_tokens=max_tokens)
        
        # Extract generated text
        generated = result[0]['generated_text']
        
        # Remove prompt
        answer = generated.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
        answer = answer.replace("<|eot_id|>", "").strip()
        
        return answer


class OpenAILLM(LLMInterface):
    """
    OpenAI API integration (GPT-4, GPT-3.5)
    """
    
    def __init__(self, model: str = "gpt-4", api_key: Optional[str] = None):
        if not OPENAI_AVAILABLE:
            raise ImportError("openai not installed")
        
        self.model = model
        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        
        logger.info(f"OpenAI LLM initialized: {model}")
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate response using OpenAI API"""
        
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are ChemReact, an AI assistant specialized in chemical synthesis and reaction optimization. Provide accurate, evidence-based answers."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            max_tokens=max_tokens,
            temperature=0.7
        )
        
        return response.choices[0].message.content


class MockLLM(LLMInterface):
    """
    Mock LLM for testing without actual LLM
    Returns evidence-based responses
    """
    
    def generate(self, prompt: str, max_tokens: int = 512) -> str:
        """Generate mock response"""
        return """Based on the retrieved evidence from ChemReact-KG:

The recommended approach uses the conditions from Evidence 1, which showed the highest yield and greenness score. Specifically:

**Recommended Conditions:**
- Solvent: As indicated in the evidence
- Temperature: Optimal range provided
- Catalyst: As specified
- Expected Yield: Based on similar reactions

**Reasoning:**
The evidence suggests this approach because it balances yield with environmental considerations while maintaining practical feasibility.

**Alternative Approaches:**
Evidence items 2 and 3 provide alternative conditions that may be suitable depending on specific requirements.

Note: This is a mock response. Actual LLM would provide more detailed analysis."""


class ChemReactSystem:
    """
    Complete ChemReact System
    Integrates CARE-RAG with LLM for full synthesis planning
    
    Implements Chapter 6 workflow:
    1. User asks chemistry question
    2. CARE-RAG retrieves relevant evidence from KG
    3. Evidence is formatted as context
    4. LLM generates grounded response
    5. System returns complete answer with evidence
    """
    
    def __init__(self, 
                 llm_backend: str = "mock",
                 llm_model_path: Optional[str] = None,
                 neo4j_uri: str = "bolt://localhost:7687",
                 neo4j_user: str = "neo4j",
                 neo4j_password: str = "chemreact123"):
        """
        Initialize ChemReact System
        
        Args:
            llm_backend: "local", "openai", or "mock"
            llm_model_path: Path to local model or OpenAI model name
            neo4j_uri: Neo4j connection URI
            neo4j_user: Neo4j username
            neo4j_password: Neo4j password
        """
        
        # Initialize CARE-RAG
        logger.info("Initializing CARE-RAG engine...")
        self.care_rag = CARERAGEngine(neo4j_uri, neo4j_user, neo4j_password)
        
        # Initialize LLM
        logger.info(f"Initializing LLM backend: {llm_backend}")
        if llm_backend == "local":
            self.llm = LocalLLM(llm_model_path or "meta-llama/Llama-3-7B-Instruct")
        elif llm_backend == "openai":
            self.llm = OpenAILLM(llm_model_path or "gpt-4")
        else:  # mock
            self.llm = MockLLM()
        
        logger.info("ChemReact System initialized successfully")
    
    def query(self, user_query: str, k: int = 5, explain_reasoning: bool = True) -> ChemReactResponse:
        """
        Main query interface
        
        This implements the complete CARE-RAG → LLM pipeline from Chapter 6
        
        Args:
            user_query: Natural language chemistry question
            k: Number of evidence items to retrieve
            explain_reasoning: Whether to include reasoning in response
            
        Returns:
            ChemReactResponse with answer and evidence
        """
        
        logger.info(f"Processing query: {user_query}")
        
        # Step 1: CARE-RAG Retrieval
        logger.info("Step 1: Retrieving evidence from KG...")
        retrieval_result = self.care_rag.query(user_query, k=k)
        
        # Step 2: Prepare LLM Context
        logger.info("Step 2: Preparing LLM context...")
        llm_context = self.care_rag.prepare_llm_context(retrieval_result)
        
        # Step 3: Construct LLM Prompt
        prompt = self._construct_prompt(user_query, llm_context, retrieval_result)
        
        # Step 4: Generate LLM Response
        logger.info("Step 3: Generating LLM response...")
        answer = self.llm.generate(prompt)
        
        # Step 5: Package Response
        response = ChemReactResponse(
            query=user_query,
            query_type=retrieval_result.query_type.value,
            evidence_count=len(retrieval_result.evidence),
            confidence=retrieval_result.confidence,
            answer=answer,
            evidence_used=retrieval_result.evidence,
            reasoning=self._extract_reasoning(answer) if explain_reasoning else None
        )
        
        logger.info("Query completed successfully")
        return response
    
    def _construct_prompt(self, user_query: str, context: str, 
                         retrieval_result: RetrievalResult) -> str:
        """Construct prompt for LLM with evidence"""
        
        prompt = f"""Based on the following evidence retrieved from the ChemReact Knowledge Graph, answer the user's chemistry question.

{context}

---

**User Question:** {user_query}

**Instructions:**
- Provide a detailed, evidence-based answer
- Reference specific evidence items by number
- Include reaction conditions (solvent, temperature, catalyst, time)
- Mention yields and greenness scores
- Explain the reasoning behind your recommendations
- If multiple approaches exist, compare them
- Consider both effectiveness and environmental impact

**Answer:**"""
        
        return prompt
    
    def _extract_reasoning(self, answer: str) -> Optional[str]:
        """Extract reasoning section from answer (if present)"""
        # Simple extraction - could be improved
        if "Reasoning:" in answer:
            reasoning = answer.split("Reasoning:")[-1].split("\n\n")[0]
            return reasoning.strip()
        return None
    
    def batch_query(self, queries: List[str]) -> List[ChemReactResponse]:
        """Process multiple queries"""
        return [self.query(q) for q in queries]
    
    def close(self):
        """Close connections"""
        self.care_rag.close()


def demo():
    """
    Demonstration of complete ChemReact system
    Shows the full CARE-RAG → LLM pipeline
    """
    
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║              ChemReact Complete System                    ║
    ║        CARE-RAG + LLM for Synthesis Planning              ║
    ╚═══════════════════════════════════════════════════════════╝
    
    This demonstrates the complete workflow from Chapter 6:
    User Query → CARE-RAG Retrieval → LLM Generation → Response
    """)
    
    # Initialize system (using mock LLM for demo)
    print("\n🔧 Initializing ChemReact System...")
    system = ChemReactSystem(
        llm_backend="mock",  # Change to "local" or "openai" for real LLM
        neo4j_uri="bolt://localhost:7687",
        neo4j_user="neo4j",
        neo4j_password="chemreact123"
    )
    
    # Example queries from Chapter 6 use cases
    queries = [
        "How do I synthesize aspirin from salicylic acid?",
        "What are the greenest conditions for esterification?",
        "How can I optimize the yield of the Heck reaction?",
        "What is the mechanism of the Diels-Alder reaction?",
        "Suggest conditions for forming C-C bonds sustainably"
    ]
    
    print("\n" + "="*70)
    print("Running Chapter 6 Test Queries")
    print("="*70)
    
    for i, query in enumerate(queries, 1):
        print(f"\n📝 Query {i}: {query}")
        print("-" * 70)
        
        # Process query through complete system
        response = system.query(query, k=3)
        
        # Display results
        print(f"\n📊 Results:")
        print(f"   Query Type: {response.query_type}")
        print(f"   Confidence: {response.confidence:.2f}")
        print(f"   Evidence Items: {response.evidence_count}")
        
        print(f"\n🔬 Evidence Used:")
        for j, evidence in enumerate(response.evidence_used, 1):
            print(f"   {j}. {evidence.reaction_class} "
                  f"(Yield: {evidence.yield_value}%, "
                  f"Greenness: {evidence.greenness_score:.1f if evidence.greenness_score else 'N/A'}, "
                  f"Relevance: {evidence.relevance_score:.2f})")
        
        print(f"\n💡 ChemReact Answer:")
        print(f"   {response.answer[:500]}...")  # First 500 chars
        
        print("\n" + "="*70)
    
    system.close()
    print("\n✅ Demo complete!")
    print("\nTo use with real LLM:")
    print("  1. Install: pip install transformers torch")
    print("  2. Change llm_backend='local' or 'openai'")
    print("  3. Provide model path or API key")


def interactive_mode():
    """Interactive query mode"""
    
    print("""
    ╔═══════════════════════════════════════════════════════════╗
    ║         ChemReact Interactive Mode                        ║
    ╚═══════════════════════════════════════════════════════════╝
    """)
    
    # Initialize system
    system = ChemReactSystem(llm_backend="mock")
    
    print("\nAsk chemistry questions! (type 'quit' to exit)")
    print("Examples:")
    print("  - How do I make aspirin?")
    print("  - What are green alternatives for esterification?")
    print("  - Optimize Heck reaction conditions")
    
    while True:
        print("\n" + "-"*60)
        user_input = input("\n🧪 Your question: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            break
        
        if not user_input:
            continue
        
        try:
            # Process query
            response = system.query(user_input, k=3)
            
            # Display results
            print(f"\n📊 Query Type: {response.query_type}")
            print(f"📊 Confidence: {response.confidence:.2f}")
            print(f"📊 Evidence: {response.evidence_count} reactions")
            
            print(f"\n💡 Answer:\n{response.answer}")
            
            print(f"\n🔬 Evidence:")
            for i, ev in enumerate(response.evidence_used, 1):
                print(f"  {i}. {ev.reaction_class} - Yield: {ev.yield_value}%")
        
        except Exception as e:
            print(f"\n❌ Error: {e}")
    
    system.close()
    print("\nGoodbye! 👋")


if __name__ == '__main__':
    import sys
    
    if len(sys.argv) > 1 and sys.argv[1] == '--interactive':
        interactive_mode()
    else:
        demo()