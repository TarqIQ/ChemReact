#!/usr/bin/env python3
"""
Test script to verify all required imports for QLoRA fine-tuning.
"""

def test_imports():
    """Test that all required modules can be imported"""
    
    print("Testing imports for QLoRA training setup...")
    
    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForCausalLM
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from trl import SFTTrainer
        from datasets import Dataset
        import bitsandbytes as bnb
        
        print("✓ All imports successful!")
        print(f"PyTorch version: {torch.__version__}")
        print(f"Transformers version: {AutoModelForCausalLM.__module__.split('.')[0]}")
        print(f"PEFT version: {get_peft_model.__module__.split('.')[0]}")
        
        # Test that we can create a basic LoRA config
        lora_config = LoraConfig(
            r=64,
            lora_alpha=16,
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM"
        )
        
        print("✓ LoRA configuration created successfully!")
        print("✓ QLoRA setup is ready for implementation")
        
        return True
        
    except Exception as e:
        print(f"✗ Import test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_imports()
    if not success:
        exit(1)