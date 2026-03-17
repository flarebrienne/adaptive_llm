import sys
sys.path.insert(0, '/home/cc/ES-dLLM')

import torch
from transformers import AutoTokenizer, AutoModel
from models.hook_model import transform_llada_model
from generate import batch_generate

# Load model
model_path = 'GSAI-ML/LLaDA-8B-Instruct'
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
model = AutoModel.from_pretrained(model_path, trust_remote_code=True)
model = model.to(device='cuda:0', dtype=torch.bfloat16).eval()

# Transform for ES-dLLM
transform_llada_model(model)
print("✓ Model transformed")

# Create a simple prompt
messages = [{"role": "user", "content": "What is 2+2?"}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
prompt_ids = tokenizer(prompt, return_tensors="pt")['input_ids'].cuda()

print(f"\nPrompt length: {prompt_ids.shape[1]}")

# Test 1: Vanilla (no ES-dLLM)
print("\n=== TEST 1: VANILLA ===")
config_vanilla = {
    'gen_length': 128,
    'block_length': 64,
    'temperature': 0.0,
    'use_kvcache': True,
    'ESdLLM_mode': None,  # Disabled
    'token_per_step': 1,
    'cfg_scale': 0.0,
    'parallel_mode': False,
    'threshold': None,
    'print_log': False,
    'record_time': False,  # Disabled - incompatible with kvcache
    'statistics': False,   # Disabled - incompatible with kvcache
    'delay_eos_generation': True,
    'sparse_kv': 1.0,
    'delay_step': -1,
    'top_p': 0.95,
    'top_k': 50,
}

import time
start = time.time()
output_vanilla, info_vanilla = batch_generate(model, prompt_ids, None, config_vanilla)
elapsed_vanilla = time.time() - start

text_vanilla = tokenizer.decode(output_vanilla[0, prompt_ids.shape[1]:], skip_special_tokens=True)
print(f"Time: {elapsed_vanilla:.2f}s")
print(f"Generated: {text_vanilla[:100]}...")

# Test 2: ES-dLLM
print("\n=== TEST 2: ES-dLLM ===")
config_esdllm = {
    'gen_length': 128,
    'block_length': 64,
    'temperature': 0.0,
    'use_kvcache': True,
    'ESdLLM_mode': 'HiddenState',  # ENABLED
    'importance_score_alpha': 0.5,
    'proportion_steps': [(1.0, 0), (0.5, 0.125), (0.5, 0.25)],
    'block_update_freq': 64,
    'prompt_update_freq': 64,
    'token_per_step': 1,
    'cfg_scale': 0.0,
    'parallel_mode': False,
    'threshold': None,
    'print_log': False,
    'record_time': False,
    'statistics': False,
    'delay_eos_generation': True,
    'sparse_kv': 1.0,
    'delay_step': -1,
    'top_p': 0.95,
    'top_k': 50,
}

start = time.time()
output_esdllm, info_esdllm = batch_generate(model, prompt_ids, None, config_esdllm)
elapsed_esdllm = time.time() - start

text_esdllm = tokenizer.decode(output_esdllm[0, prompt_ids.shape[1]:], skip_special_tokens=True)
print(f"Time: {elapsed_esdllm:.2f}s")
print(f"Generated: {text_esdllm[:100]}...")

print(f"\n=== COMPARISON ===")
print(f"Vanilla:  {elapsed_vanilla:.2f}s")
print(f"ES-dLLM:  {elapsed_esdllm:.2f}s")
print(f"Speedup:  {elapsed_vanilla/elapsed_esdllm:.2f}×")

if elapsed_vanilla / elapsed_esdllm < 1.3:
    print("\n⚠️ WARNING: ES-dLLM is NOT working properly! Speedup should be ~1.5-2×")
    print("Expected speedup from ES-dLLM paper: ~2× on GSM8K")
else:
    print("\n✓ ES-dLLM is working correctly!")