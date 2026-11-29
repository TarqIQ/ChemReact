#!/usr/bin/env python3
"""
scripts/eval_system.py

Real ChemReact system implementation for evaluation.

Integrates:
- QLoRA-fine-tuned Llama-3.1-8B-Instruct (from training adapters)
- CARE-RAG retrieval over Neo4j ChemReact-KG
- Zero-shot Llama-3.1-8B-Instruct baseline

Provides:
- ChemReactSystem: full system with fine-tuned model + CARE-RAG
- LlamaZeroShot: base model only, no RAG
- Both expose .query(text, k, seed) interface for evaluation harness
"""

import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

from care_rag.query_processor import QueryType
from care_rag.retrieval_engine import ContextAwareRetriever, Evidence

logger = logging.getLogger(__name__)

# Paths
BASE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
ADAPTER_PATH = "scripts/results/chemllm_finetuned_seed456"
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USER = "neo4j"
NEO4J_PASSWORD = "password"


class _QueryResult:
    """Lightweight result object matching evaluation harness expectations."""
    def __init__(self, answer, evidence_used, confidence, latency_ms,
                 model_checkpoint, seed):
        self.answer = answer
        self.evidence_used = evidence_used
        self.confidence = confidence
        self.latency_ms = latency_ms
        self.model_checkpoint = model_checkpoint
        self.seed = seed


class ChemReactSystem:
    """Full ChemReact system: QLoRA-fine-tuned Llama-3.1-8B + CARE-RAG."""

    def __init__(self, adapter_path=ADAPTER_PATH, neo4j_uri=NEO4J_URI,
                 neo4j_user=NEO4J_USER, neo4j_password=NEO4J_PASSWORD):
        logger.info("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info("Loading base model with 4-bit quantisation...")
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        self.base_model = AutoModelForCausalLM.from_pretrained(
            BASE_MODEL,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )

        logger.info(f"Loading QLoRA adapters from {adapter_path}...")
        self.model = PeftModel.from_pretrained(self.base_model, adapter_path)
        self.model.eval()

        logger.info("Connecting to Neo4j CARE-RAG...")
        self.retriever = ContextAwareRetriever(
            neo4j_uri=neo4j_uri,
            neo4j_user=neo4j_user,
            neo4j_password=neo4j_password,
            hub_penalty_lambda=0.1,
        )
        logger.info("ChemReactSystem ready.")

    def query(self, text, k=5, seed=None):
        """Run full CARE-RAG → LLM pipeline."""
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        t0 = time.time()

        # CARE-RAG retrieval
        processed_query = {
            "original_query": text,
            "query_type": None,
            "entities": {},
        }

        try:
            retrieval_result = self.retriever.retrieve(processed_query, k=k)
            evidence_list = retrieval_result.evidence
        except Exception as e:
            logger.warning(f"CARE-RAG retrieval failed: {e}")
            evidence_list = []
            retrieval_result = None

        # Build context string from evidence
        context_parts = [
            "# ChemReact Knowledge Base Evidence",
            "",
            f"Query Type: {retrieval_result.query_type.value if retrieval_result else 'unknown'}",
            f"Confidence: {retrieval_result.confidence:.2f}" if retrieval_result else "",
            "",
            "## Retrieved Reactions:",
            "",
        ]
        for i, ev in enumerate(evidence_list, 1):
            context_parts.append(f"### Evidence {i} (Relevance: {ev.relevance_score:.2f})")
            context_parts.append(f"- **Reaction Class**: {ev.reaction_class}")
            context_parts.append(f"- **Reaction SMILES**: `{ev.reaction_smiles}`")
            if ev.conditions:
                context_parts.append(f"- **Conditions**: {ev.conditions}")
            if ev.yield_value:
                context_parts.append(f"- **Yield**: {ev.yield_value}%")
            context_parts.append("")

        context = "\n".join(context_parts)

        # LLM generation
        prompt = (
            "You are ChemReact, an AI assistant specialized in chemical synthesis "
            "and reaction optimization. Answer with ONLY the reaction SMILES in the "
            "format: reactants>>products. No explanations, no markdown, no extra text. "
            "Just the SMILES.\n\n"
            f"{context}\n\n"
            f"---\n\n**User Question:** {text}\n\n"
            "**Reaction SMILES:**"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        if "<|start_header_id|>assistant<|end_header_id|>" in generated:
            answer = generated.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
        else:
            answer = generated[len(prompt):]
        answer = answer.strip()

        latency_ms = int((time.time() - t0) * 1000)

        return _QueryResult(
            answer=answer,
            evidence_used=evidence_list,
            confidence=retrieval_result.confidence if retrieval_result else 0.0,
            latency_ms=latency_ms,
            model_checkpoint=ADAPTER_PATH,
            seed=seed,
        )

    def close(self):
        if hasattr(self, "retriever"):
            self.retriever.close()


class LlamaZeroShot:
    """Llama-3.1-8B-Instruct zero-shot baseline (no fine-tuning, no RAG)."""

    def __init__(self, model_path=BASE_MODEL):
        logger.info("Loading Llama-3.1-8B-Instruct base model (zero-shot)...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4",
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
        )
        self.model.eval()
        logger.info("LlamaZeroShot ready.")

    def query(self, text, k=5, seed=None):
        """Zero-shot generation without retrieval."""
        if seed is not None:
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)

        t0 = time.time()

        prompt = (
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "You are an AI assistant specialized in chemical synthesis and reaction optimization. "
            "Answer with ONLY the reaction SMILES in the format: reactants>>products. "
            "No explanations, no markdown, no extra text. Just the SMILES.\n\n"
            "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
            f"{text}\n\n"
            "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        )

        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                inputs.input_ids,
                attention_mask=inputs.attention_mask,
                max_new_tokens=512,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
            )

        generated = self.tokenizer.decode(outputs[0], skip_special_tokens=False)
        if "<|start_header_id|>assistant<|end_header_id|>" in generated:
            answer = generated.split("<|start_header_id|>assistant<|end_header_id|>")[-1]
        else:
            answer = generated[len(prompt):]
        answer = answer.strip()

        latency_ms = int((time.time() - t0) * 1000)

        return _QueryResult(
            answer=answer,
            evidence_used=[],
            confidence=0.0,
            latency_ms=latency_ms,
            model_checkpoint=BASE_MODEL,
            seed=seed,
        )

    def close(self):
        pass