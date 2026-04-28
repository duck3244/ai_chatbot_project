#!/usr/bin/env python3
"""
Pre-download models to avoid download during testing
Downloads KoGPT2 and SD 1.4 models to cache
"""
import sys
import os

print("="*60)
print("Model Pre-download Script")
print("Downloads models to HuggingFace cache")
print("="*60)

# Set cache directory
cache_dir = os.path.expanduser("~/.cache/huggingface/hub")
print(f"\nCache directory: {cache_dir}")

# Download KoGPT2
print("\n" + "="*60)
print("1. Downloading KoGPT2 (skt/kogpt2-base-v2)")
print("   Size: ~350MB")
print("="*60)

try:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import torch
    
    model_name = "skt/kogpt2-base-v2"
    
    print("Downloading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    print("✓ Tokenizer downloaded")
    
    print("Downloading model...")
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float16,
        low_cpu_mem_usage=True,
    )
    print("✓ Model downloaded")
    
    # Test
    print("Testing model...")
    test_input = tokenizer("안녕하세요", return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**test_input, max_length=20)
    print("✓ Model works!")
    
    del model
    del tokenizer
    torch.cuda.empty_cache()
    
except Exception as e:
    print(f"❌ KoGPT2 download failed: {e}")
    import traceback
    traceback.print_exc()

# Download Stable Diffusion 1.4
print("\n" + "="*60)
print("2. Downloading Stable Diffusion 1.4")
print("   Size: ~4GB (this will take a while)")
print("="*60)

try:
    from diffusers import StableDiffusionPipeline
    import torch
    
    model_name = "CompVis/stable-diffusion-v1-4"
    
    print("Downloading Stable Diffusion 1.4...")
    print("(This may take 5-10 minutes depending on your connection)")
    
    pipe = StableDiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        safety_checker=None,
        requires_safety_checker=False,
    )
    print("✓ Stable Diffusion downloaded")
    
    del pipe
    torch.cuda.empty_cache()
    
except Exception as e:
    print(f"❌ Stable Diffusion download failed: {e}")
    import traceback
    traceback.print_exc()

print("\n" + "="*60)
print("Download Complete!")
print("="*60)
print("\nModels are cached and ready for use.")
print("You can now run: python test_rtx4060.py")
print("="*60)
