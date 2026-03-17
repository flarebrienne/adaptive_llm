#!/usr/bin/env python3
"""
Three-way comparison: Vanilla vs ES-dLLM vs Adaptive (Ours)
With proper throughput measurement.
"""

import sys
import os

# ========== ADD PATHS FIRST ==========
script_dir = os.path.dirname(os.path.abspath(__file__))
project_dir = os.path.dirname(script_dir)
sys.path.insert(0, project_dir)

# Add ES-dLLM
ESDLLM_PATH = os.path.join(project_dir, '..', 'ES-dLLM')
ESDLLM_PATH = os.path.abspath(ESDLLM_PATH)
if os.path.exists(ESDLLM_PATH):
    sys.path.insert(0, ESDLLM_PATH)
    print(f"✓ ES-dLLM path added: {ESDLLM_PATH}")
else:
    print(f"⚠ WARNING: ES-dLLM not found at {ESDLLM_PATH}")
# =====================================

import argparse
import json
import torch
import time
from collections import defaultdict
from tqdm import tqdm
import numpy as np
from typing import Dict, List, Tuple

from transformers import AutoTokenizer, AutoModel
from datasets import load_dataset

# ========== COMPATIBILITY PATCH ==========
def patch_transformers_compatibility():
    """Fix compatibility between LLaDA/Dream and transformers"""
    from transformers.modeling_utils import PreTrainedModel
    
    original_getattribute = PreTrainedModel.__getattribute__
    
    def patched_getattribute(self, name):
        if name == 'all_tied_weights_keys':
            try:
                tied_weights = original_getattribute(self, '_tied_weights_keys')
                return tied_weights if tied_weights else {}
            except AttributeError:
                return {}
        return original_getattribute(self, name)
    
    PreTrainedModel.__getattribute__ = patched_getattribute
    
    original_tie_weights = PreTrainedModel.tie_weights
    
    def patched_tie_weights(self, missing_keys=None, recompute_mapping=None):
        import inspect
        sig = inspect.signature(original_tie_weights)
        if 'missing_keys' in sig.parameters:
            return original_tie_weights(self, missing_keys=missing_keys, recompute_mapping=recompute_mapping)
        else:
            return original_tie_weights(self)
    
    PreTrainedModel.tie_weights = patched_tie_weights
    print("✓ Applied transformers compatibility patches")

patch_transformers_compatibility()
# =========================================

from src.generation.adaptive_es_dllm import batch_generate, get_mask_token_id
from src.config.task_configs import get_expected_convergence_step, TASK_CONVERGENCE_STEPS
from src.evaluation.benchmarks import load_benchmark, check_accuracy


class ThreeWayEvaluator:
    """Evaluator for Vanilla, ES-dLLM, and Adaptive methods."""
    
    def __init__(self, model_name: str, gpu_id: int = 0):
        self.model_name = model_name
        
        model_paths = {
            'llada-instruct': 'GSAI-ML/LLaDA-8B-Instruct',
            'dream-instruct': 'Dream-org/Dream-v0-Instruct-7B',
        }
        
        model_path = model_paths[model_name]
        
        print(f"Loading {model_name}...")
        
        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True
        )
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load model with compatibility patches
        import warnings
        warnings.filterwarnings('ignore')
        
        from transformers.modeling_utils import PreTrainedModel
        
        # Save originals
        original_tie_weights = PreTrainedModel.tie_weights
        original_init = None
        
        # Disable tie_weights temporarily
        PreTrainedModel.tie_weights = lambda self, *args, **kwargs: None
        
        try:
            # For Dream, we need to patch the __init__ to remove weights_only
            if 'dream' in model_name:
                # Monkey-patch PreTrainedModel.__init__ to filter out weights_only
                import inspect
                
                # Get the original __init__
                from transformers.modeling_utils import PreTrainedModel as PTM
                original_init = PTM.__init__
                
                def patched_init(self, config, *inputs, **kwargs):
                    # Remove weights_only if present
                    kwargs.pop('weights_only', None)
                    # Call original
                    return original_init(self, config, *inputs, **kwargs)
                
                PTM.__init__ = patched_init
            
            # Load model
            self.model = AutoModel.from_pretrained(
                model_path,
                trust_remote_code=True,
                torch_dtype=torch.bfloat16,
            )
            
            self.model = self.model.to(
                device=f"cuda:{gpu_id}",
                dtype=torch.bfloat16
            )
            self.model.eval()
            
        finally:
            # Restore originals
            PreTrainedModel.tie_weights = original_tie_weights
            if original_init is not None:
                from transformers.modeling_utils import PreTrainedModel as PTM
                PTM.__init__ = original_init
        
        # Transform model for ES-dLLM
        print("Transforming model for ES-dLLM...")
        try:
            if 'llada' in model_name:
                from models.hook_model import transform_llada_model
                transform_llada_model(self.model)
                print("✓ LLaDA model transformed for ES-dLLM")
            else:
                from models.hook_model import transform_dream_model
                transform_dream_model(self.model)
                print("✓ Dream model transformed for ES-dLLM")
        except ImportError as e:
            print(f"⚠ WARNING: Could not import ES-dLLM transforms: {e}")
        
        self.mask_id = get_mask_token_id(model_name)
        
        print("✓ Model loaded\n")
    
    def get_config(self, method: str, task_type: str, model_short: str) -> Dict:
        """Get configuration for each method."""
        
        expected_step = get_expected_convergence_step(model_short, task_type)
        
        if method == "vanilla":
            return {
                'gen_length': 256,
                'block_length': 64,
                'token_per_step': 1,
                'temperature': 0.0,
                'top_p': 0.95,
                'top_k': 50,
                'mask_id': self.mask_id,
                'use_esdllm': False,
                'use_kvcache': True,
                'ESdLLM_mode': None,
                'enable_adaptive_stop': False,
            }
        
        elif method == "esdllm":
            return {
                'gen_length': 256,
                'block_length': 64,
                'token_per_step': 1,
                'temperature': 0.0,
                'top_p': 0.95,
                'top_k': 50,
                'mask_id': self.mask_id,
                'use_esdllm': True,
                'use_kvcache': True,
                'ESdLLM_mode': 'HiddenState',
                'proportion_steps': [(1.0, 0), (0.5, 0.125), (0.5, 0.25)],
                'block_update_freq': 64,
                'prompt_update_freq': 64,
                'importance_score_alpha': 0.5,
                'enable_adaptive_stop': False,
            }
        
        else:  # adaptive
            adaptive_steps = int(expected_step * 1.4)  # Increase buffer from 1.2 to 1.4
            adaptive_gen_length = adaptive_steps * 4
            adaptive_gen_length = (adaptive_gen_length // 64) * 64
            adaptive_gen_length = max(64, adaptive_gen_length)
            
            return {
                'gen_length': adaptive_gen_length,
                'block_length': 64,
                'token_per_step': 1,
                'temperature': 0.0,
                'top_p': 0.95,
                'top_k': 50,
                'mask_id': self.mask_id,
                'use_esdllm': True,
                'use_kvcache': True,
                'ESdLLM_mode': 'HiddenState',
                'proportion_steps': [(1.0, 0.0), (0.4, 0.15), (0.3, 0.30)],
                'block_update_freq': 32,
                'prompt_update_freq': 32,
                'importance_score_alpha': 0.5,
                'enable_adaptive_stop': True,
                'convergence_threshold': 0.92,  # Lower from 0.95 to 0.92
                'expected_steps': expected_step,
                'adaptive_steps': adaptive_steps,
            }
    def run_batch(self, prompts, method, benchmark_type):
        """Run generation on batch."""
        # Tokenize with padding for batching
        encoded = self.tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=512
        )
        
        prompt_ids = encoded['input_ids'].cuda()
        attention_mask = encoded['attention_mask'].cuda()
        
        # Get config
        task_map = {'gsm8k': 'math', 'hellaswag': 'commonsense', 
                    'arc_easy': 'science', 'math': 'math'}
        task_type = task_map.get(benchmark_type, 'math')
        model_short = 'llada' if 'llada' in self.model_name else 'dream'
        config = self.get_config(method, task_type, model_short)
        
        if method == "adaptive":
            print(f"    [Adaptive] Gen length: {config['gen_length']} (vs 256)")
        
        # Generate
        torch.cuda.synchronize()
        start = time.time()
        
        output, stats = batch_generate(
            self.model,
            prompt_ids,
            attention_mask,
            config
        )
        
        torch.cuda.synchronize()
        elapsed = time.time() - start
        
        # Decode
        # Decode
        results = []
        for i in range(len(prompts)):
            gen_ids = output[i, prompt_ids.shape[1]:]
            text = self.tokenizer.decode(gen_ids, skip_special_tokens=True)
            results.append(text)
            
            # DEBUG: Print first few generations
            if method == "vanilla" and i < 3:
                print(f"\n[DEBUG Sample {i}]")
                print(f"Generated: {text[:200]}")
        
        return results, elapsed, config['gen_length']
    
    def evaluate_method(self, samples, method_name, benchmark_type, batch_size=8):
        """Evaluate a single method."""
        print(f"\n{'='*70}")
        print(f"RUNNING: {method_name.upper()}")
        print(f"{'='*70}")
        
        all_times = []
        all_correct = []
        total_tokens = 0
        total_time = 0
        
        for batch_start in tqdm(range(0, len(samples), batch_size), desc=method_name):
            batch_end = min(batch_start + batch_size, len(samples))
            batch_samples = samples[batch_start:batch_end]
            batch_prompts = [s['prompt'] for s in batch_samples]
            
            generated_texts, elapsed, gen_length = self.run_batch(
                batch_prompts, method_name, benchmark_type
            )
            
            for sample, generated in zip(batch_samples, generated_texts):
                correct = check_accuracy(generated, sample['answer'], benchmark_type)
                all_correct.append(correct)
            
            batch_size_actual = len(batch_prompts)
            time_per_sample = elapsed / batch_size_actual
            all_times.extend([time_per_sample] * batch_size_actual)
            
            total_tokens += gen_length * batch_size_actual
            total_time += elapsed
        
        accuracy = np.mean(all_correct) * 100
        avg_time = np.mean(all_times)
        throughput_tps = total_tokens / total_time if total_time > 0 else 0
        
        print(f"\n✓ {method_name.upper()} complete")
        print(f"  Accuracy: {accuracy:.1f}% ({sum(all_correct)}/{len(all_correct)})")
        print(f"  Avg time/sample: {avg_time:.3f}s")
        print(f"  Throughput: {throughput_tps:.1f} tokens/sec")
        
        return {
            'method': method_name,
            'accuracy': accuracy,
            'avg_time': avg_time,
            'throughput_tps': throughput_tps,
            'total': len(samples),
            'correct': sum(all_correct)
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=['llada-instruct'],
                       choices=['llada-instruct', 'dream-instruct'])
    parser.add_argument('--benchmarks', nargs='+', default=['gsm8k'],
                       choices=['gsm8k', 'hellaswag', 'math', 'arc_easy'])
    parser.add_argument('--methods', nargs='+', 
                       default=['vanilla', 'esdllm', 'adaptive'],
                       choices=['vanilla', 'esdllm', 'adaptive'])
    parser.add_argument('--n_samples', type=int, default=100)
    parser.add_argument('--batch_size', type=int, default=16)
    parser.add_argument('--gpu', type=int, default=0)
    args = parser.parse_args()
    
    all_results = {}
    
    for model_name in args.models:
        print(f"\n{'#'*70}")
        print(f"# MODEL: {model_name.upper()}")
        print(f"{'#'*70}")
        
        evaluator = ThreeWayEvaluator(model_name, gpu_id=args.gpu)
        model_results = {}
        
        for benchmark in args.benchmarks:
            print(f"\n{'#'*70}")
            print(f"# BENCHMARK: {benchmark.upper()}")
            print(f"{'#'*70}")
            
            samples = load_benchmark(benchmark, args.n_samples, evaluator.tokenizer)
            bench_results = {}
            
            for method in args.methods:
                result = evaluator.evaluate_method(
                    samples, method, benchmark, args.batch_size
                )
                bench_results[method] = result
            
            # Print results
            print(f"\n{'='*70}")
            print(f"RESULTS: {model_name.upper()} on {benchmark.upper()}")
            print(f"{'='*70}")
            print(f"{'Method':<15} {'Accuracy':<12} {'Time/Sample':<15} {'Throughput':<15} {'Speedup'}")
            print("-"*70)
            
            # Get baseline
            if 'vanilla' in bench_results:
                baseline = bench_results['vanilla']
            elif bench_results:
                baseline = list(bench_results.values())[0]
            else:
                continue
            
            for method in args.methods:
                if method not in bench_results:
                    continue
                result = bench_results[method]
                latency_speedup = baseline['avg_time'] / result['avg_time']
                throughput_speedup = result['throughput_tps'] / baseline['throughput_tps']
                
                print(f"{method.upper():<15} "
                      f"{result['accuracy']:>6.1f}%      "
                      f"{result['avg_time']:>8.3f}s       "
                      f"{result['throughput_tps']:>8.1f} TPS    "
                      f"{latency_speedup:.2f}× / {throughput_speedup:.2f}×")
            
            print("="*70)
            
            model_results[benchmark] = bench_results
        
        all_results[model_name] = model_results
    
    # Save results
    output_file = f"results/threeway_comparison_{args.n_samples}samples.json"
    os.makedirs("results", exist_ok=True)
    
    with open(output_file, 'w') as f:
        json.dump(all_results, f, indent=2, default=float)
    
    print(f"\n{'='*70}")
    print(f"✓ Results saved to: {output_file}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()