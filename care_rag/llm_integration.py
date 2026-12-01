# care_rag/llm_integration.py

"""LLM integration backends for ChemReact (§2.3).

Supports multiple backends:
- Local: QLoRA-fine-tuned Llama-3.1-8B-Instruct (build plan §1.3)
- OpenAI: GPT-4o / Claude (frontier reference baselines, §3.3)
- Mock: For testing without an LLM
"""

import json
import logging
import os
from dataclasses import dataclass, field
from typing import List, Optional

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


@dataclass
class ChemReactResponse:
    """Complete response from ChemReact system."""
    query: str
    query_type: str
    evidence_count: int
    confidence: float
    answer: str
    evidence_used: List = field(default_factory=list)
    reasoning: Optional[str] = None
    latency_ms: Optional[int] = None
    model_checkpoint: Optional[str] = None
    seed: Optional[int] = None


class LLMInterface:
    """Base interface for LLM backends."""

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        raise NotImplementedError

    def generate_with_metadata(
        self, prompt: str, max_tokens: int = 512, **kwargs
    ) -> tuple[str, dict]:
        """Generate response with metadata (latency, tokens, etc.)."""
        raise NotImplementedError


class LocalLLM(LLMInterface):
    """Local LLM using transformers — QLoRA-fine-tuned Llama-3.1-8B-Instruct (§1.3)."""

    def __init__(
        self,
        model_path: str = "meta-llama/Llama-3.1-8B-Instruct",
        load_in_4bit: bool = True,
        torch_dtype: str = "bf16",
        device_map: str = "auto",
    ):
        try:
            import torch
            from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
        except ImportError as e:
            raise ImportError(f"transformers/torch not installed: {e}")

        logger.info(f"Loading local LLM: {model_path}")

        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch_dtype == "bf16" else torch.float16

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            load_in_4bit=load_in_4bit,
            device_map=device_map,
            torch_dtype=dtype,
        )

        self.pipeline = None  # Lazy init
        self.model_path = model_path
        logger.info("Local LLM loaded successfully")

    def _get_pipeline(self):
        from transformers import pipeline
        if self.pipeline is None:
            self.pipeline = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
            )
        return self.pipeline

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        """Generate response using local LLM."""
        formatted_prompt = self._format_llama_prompt(prompt)
        pipe = self._get_pipeline()
        result = pipe(formatted_prompt, max_new_tokens=max_tokens, **kwargs)
        generated = result[0]["generated_text"]
        answer = self._extract_answer(generated)
        return answer

    def generate_with_metadata(
        self, prompt: str, max_tokens: int = 512, seed: Optional[int] = None, **kwargs
    ) -> tuple[str, dict]:
        """Generate with latency and metadata."""
        import time
        import torch

        start = time.time()
        if seed is not None:
            torch.manual_seed(seed)

        formatted_prompt = self._format_llama_prompt(prompt)
        pipe = self._get_pipeline()
        result = pipe(formatted_prompt, max_new_tokens=max_tokens, **kwargs)
        generated = result[0]["generated_text"]
        answer = self._extract_answer(generated)

        latency_ms = int((time.time() - start) * 1000)
        metadata = {
            "latency_ms": latency_ms,
            "model_checkpoint": self.model_path,
            "seed": seed,
        }
        return answer, metadata

    def _format_llama_prompt(self, prompt: str) -> str:
        return (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are ChemReact, an AI assistant specialized in chemical synthesis "
            "and reaction optimization. You provide accurate, evidence-based answers "
            "grounded in chemical knowledge graphs.\n\n"
            "Always:\n"
            "- Base answers on the provided evidence\n"
            "- Explain reasoning clearly\n"
            "- Include specific conditions (solvents, temperature, catalysts)\n"
            "- Mention yields and greenness scores when available\n"
            "- Cite evidence by number\n"
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{prompt}\n\n"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )

    def _extract_answer(self, generated: str) -> str:
        marker = "<|start_header_id|>assistant<|end_header_id|>"
        if marker in generated:
            answer = generated.split(marker)[-1]
            answer = answer.replace("<|eot_id|>", "").strip()
            return answer
        return generated.strip()


class OpenAILLM(LLMInterface):
    """OpenAI API integration (GPT-4o, frontier reference baseline §3.3)."""

    def __init__(self, model: str = "gpt-4o", api_key: Optional[str] = None):
        try:
            import openai
        except ImportError as e:
            raise ImportError(f"openai not installed: {e}")

        self.model = model
        self.client = openai.OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        logger.info(f"OpenAI LLM initialized: {model}")

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {
                    "role": "system",
                    "content": "You are ChemReact, an AI assistant specialized in chemical synthesis and reaction optimization. Provide accurate, evidence-based answers grounded in chemical knowledge graphs.",
                },
                {"role": "user", "content": prompt},
            ],
            max_tokens=max_tokens,
            temperature=0.7,
            **kwargs,
        )
        return response.choices[0].message.content


class MockLLM(LLMInterface):
    """Mock LLM for testing without an actual model."""

    def generate(self, prompt: str, max_tokens: int = 512, **kwargs) -> str:
        return (
            "Based on the retrieved evidence from ChemReact-KG:\n\n"
            "The recommended approach uses conditions from the highest-relevance evidence "
            "items, balancing yield with environmental considerations.\n\n"
            "Note: This is a mock response. Connect a real LLM backend for generation."
        )

    def generate_with_metadata(self, prompt, max_tokens=512, seed=None, **kwargs):
        return self.generate(prompt, max_tokens, **kwargs), {
            "latency_ms": 0,
            "model_checkpoint": "mock",
            "seed": seed,
        }


class ChemReactSystem:
    """Complete ChemReact System — integrates CARE-RAG with LLM.

    Implements the build plan §2.3 workflow:
    1. User asks chemistry question
    2. Query classification (T = f_theta(q))
    3. CARE-RAG retrieves evidence subgraph from ChemReact-KG
    4. Minimal Sufficient Evidence selection
    5. LLM generates grounded response
    6. Return answer with evidence and metadata
    """

    def __init__(
        self,
        llm_backend: str = "mock",
        llm_model_path: Optional[str] = None,
        neo4j_uri: str = "bolt://localhost:7687",
        neo4j_user: str = "neo4j",
        neo4j_password: str = "password",
    ):
        from care_rag.retrieval_engine import ContextAwareRetriever

        logger.info("Initializing CARE-RAG engine...")
        self.care_rag = ContextAwareRetriever(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
        )

        logger.info(f"Initializing LLM backend: {llm_backend}")
        if llm_backend == "local":
            self.llm = LocalLLM(model_path=llm_model_path or "meta-llama/Llama-3.1-8B-Instruct")
        elif llm_backend == "openai":
            self.llm = OpenAILLM(model=llm_model_path or "gpt-4o")
        else:
            self.llm = MockLLM()

        logger.info("ChemReact System initialized successfully")

    def query(
        self,
        user_query: str,
        k: int = 5,
        seed: Optional[int] = None,
        explain_reasoning: bool = True,
    ) -> ChemReactResponse:
        """Main query interface — full CARE-RAG → LLM pipeline (§2.3).

        Args:
            user_query: Natural language chemistry question
            k: Number of evidence items to retrieve
            seed: Random seed for reproducibility (§1.3: 3 seeds)
            explain_reasoning: Whether to extract reasoning from answer

        Returns:
            ChemReactResponse with answer, evidence, and metadata
        """
        import time

        start = time.time()
        logger.info(f"Processing query: {user_query}")

        # Step 1: CARE-RAG retrieval
        processed_query = {
            "original_query": user_query,
            "query_type": None,  # Set by retriever's query processor
            "entities": {},
        }

        # Use the retriever directly (it has its own query processor)
        from care_rag.query_processor import ChemicalQueryProcessor
        qp = ChemicalQueryProcessor()
        processed_query = qp.process(user_query)

        retrieval_result = self.care_rag.retrieve(processed_query, k=k)

        # Step 2: Prepare LLM context
        context = self.care_rag.prepare_llm_context(retrieval_result)

        # Step 3: Construct prompt
        prompt = self._construct_prompt(user_query, context, retrieval_result)

        # Step 4: Generate LLM response
        if hasattr(self.llm, "generate_with_metadata") and isinstance(self.llm, LocalLLM):
            answer, metadata = self.llm.generate_with_metadata(
                prompt, max_tokens=512, seed=seed
            )
        else:
            answer = self.llm.generate(prompt, max_tokens=512)
            metadata = {
                "latency_ms": int((time.time() - start) * 1000),
                "model_checkpoint": getattr(self.llm, "model_path", "mock"),
                "seed": seed,
            }

        # Step 5: Package response
        reasoning = self._extract_reasoning(answer) if explain_reasoning else None

        response = ChemReactResponse(
            query=user_query,
            query_type=retrieval_result.query_type.value,
            evidence_count=len(retrieval_result.evidence),
            confidence=retrieval_result.confidence,
            answer=answer,
            evidence_used=retrieval_result.evidence,
            reasoning=reasoning,
            latency_ms=metadata.get("latency_ms"),
            model_checkpoint=metadata.get("model_checkpoint"),
            seed=metadata.get("seed"),
        )

        logger.info("Query completed successfully")
        return response

    def _construct_prompt(
        self,
        user_query: str,
        context: str,
        retrieval_result,
    ) -> str:
        return (
            "Based on the following evidence retrieved from the ChemReact Knowledge Graph, "
            "answer the user's chemistry question.\n\n"
            f"{context}\n\n"
            "---\n\n"
            f"**User Question:** {user_query}\n\n"
            "**Instructions:**\n"
            "- Provide a detailed, evidence-based answer\n"
            "- Reference specific evidence items by number\n"
            "- Include reaction conditions (solvent, temperature, catalyst, time)\n"
            "- Mention yields and greenness scores\n"
            "- Explain the reasoning behind recommendations\n"
            "- Consider both effectiveness and environmental impact\n\n"
            "**Answer:**"
        )

    def _extract_reasoning(self, answer: str) -> Optional[str]:
        if "Reasoning:" in answer:
            return answer.split("Reasoning:")[-1].split("\n\n")[0].strip()
        return None

    def batch_query(
        self, queries: List[str], k: int = 5, seed: Optional[int] = None
    ) -> List[ChemReactResponse]:
        """Process multiple queries."""
        return [self.query(q, k=k, seed=seed) for q in queries]

    def close(self):
        self.care_rag.close()
