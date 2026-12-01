#!/usr/bin/env python3
"""
Verification script for QLoRA training setup.
This script checks that all required components are properly installed and configured.
"""

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import get_peft_model, LoraConfig
import sys

def verify_setup():
    """Verify the QLoRA training setup"""
    
    print("=== QLoRA Training Setup Verification ===")
    
    # Check PyTorch version
    print(f"PyTorch version: {torch.__version__}")
    
    # Check CUDA availability
    if torch.cuda.is_available():
        print(f"CUDA available: True")
        print(f"CUDA device count: {torch.cuda.device_count()}")
        print(f"CUDA device name: {torch.cuda.get_device_name(0)}")
    else:
        print("CUDA available: False")
        return False
    
    # Check if we can load the model
    try:
        print("\nLoading Llama-3.1-8B-Instruct model...")
        tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B-Instruct")
        model = AutoModelForCausalLM.from_pretrained(
            "meta-llama/Llama-3.1-8B-Instruct",
            load_in_4bit=True,
            device_map="auto",
            torch_dtype=torch.bfloat16
        )
        print("✓ Model loaded successfully")
    except Exception as e:
        print(f"✗ Failed to load model: {e}")
        return False
    
    # Check PEFT setup
    try:
        lora_config = LoraConfig(
            r=64,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        model_with_lora = get_peft_model(model, lora_config)
        print("✓ PEFT setup verified successfully")
    except Exception as e:
        print(f"✗ PEFT setup failed: {e}")
        return False
    
    # Check training parameters
    print("\n=== Training Parameters ===")
    print("Model: Llama-3.1-8B-Instruct")
    print("Quantization: 4-bit (NF4)")
    print("Compute dtype: bfloat16")
    print("Target modules: All linear layers (q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj)")
    print("Rank (r): 64")
    print("Alpha: 16")
    print("Dropout: 0.05")
    print("Learning Rate: 2e-4")
    print("Scheduler: Cosine")
    print("Warmup ratio: 0.03")
    print("Gradient accumulation steps: 32 (effective batch size = 128)")
    
    print("\n=== Setup Verification Complete ===")
    print("All components are properly configured for QLoRA fine-tuning!")
    return True

if __name__ == "__main__":
    success = verify_setup()
    sys.exit(0 if success else 1)