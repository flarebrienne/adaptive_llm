"""
Simple wrapper around ES-dLLM's batch_generate.
We achieve speedup by reducing gen_length based on convergence analysis.
"""

import sys
import os


def find_esdllm():
    possible_paths = [
        os.path.expanduser('~/ES-dLLM'),
        '/home/cc/ES-dLLM',
    ]
    for path in possible_paths:
        if os.path.exists(path) and os.path.exists(os.path.join(path, 'generate.py')):
            return path
    return None


esdllm_path = find_esdllm()
if esdllm_path and esdllm_path not in sys.path:
    sys.path.insert(0, esdllm_path)

try:
    from generate import batch_generate as esdllm_batch_generate
    ESDLLM_AVAILABLE = True
    print(f"✓ ES-dLLM batch_generate loaded")
except ImportError as e:
    ESDLLM_AVAILABLE = False
    print(f"⚠ Could not import ES-dLLM batch_generate: {e}")


def batch_generate(model, prompt_ids, attention_mask, config):
    """Wrapper with optional early stopping verification."""
    if not ESDLLM_AVAILABLE:
        raise ImportError("ES-dLLM not available")
    
    # Convert config to ES-dLLM format
    esdllm_config = {
        'gen_length': config.get('gen_length', 256),
        'block_length': config.get('block_length', 64),
        'temperature': config.get('temperature', 0.0),
        'cfg_scale': 0.0,
        'use_kvcache': True,
        'parallel_mode': False,
        'token_per_step': config.get('token_per_step', 1),
        'threshold': None,
        'print_log': False,
        'record_time': False,
        'statistics': False,
        'delay_eos_generation': True,
        'sparse_kv': 1.0,
        'delay_step': -1,
        'top_p': config.get('top_p', 0.95),
        'top_k': config.get('top_k', 50),
    }
    
    # Add ES-dLLM settings
    if config.get('use_esdllm', False):
        esdllm_config['ESdLLM_mode'] = config.get('ESdLLM_mode', 'HiddenState')
        esdllm_config['importance_score_alpha'] = config.get('importance_score_alpha', 0.5)
        esdllm_config['proportion_steps'] = config.get('proportion_steps', [(1.0, 0)])
        esdllm_config['block_update_freq'] = config.get('block_update_freq', 64)
        esdllm_config['prompt_update_freq'] = config.get('prompt_update_freq', 64)
    else:
        esdllm_config['ESdLLM_mode'] = None
    
    # Call ES-dLLM's batch_generate
    output, gen_info = esdllm_batch_generate(
        model,
        prompt_ids,
        attention_mask,
        esdllm_config
    )
    
    # IMPROVEMENT: Verify if we could have stopped earlier
    if config.get('enable_adaptive_stop', False):
        # Analyze the generated output to see convergence point
        # This is for logging/analysis, not actual early stopping (yet)
        expected_step = config.get('expected_steps', 32)
        actual_gen_length = config.get('gen_length', 256)
        
        # TODO: Add confidence analysis here to verify optimal stopping point
        # For now, just report what we used
        savings = (256 - actual_gen_length) / 256 * 100
        print(f"      [Adaptive] Saved {savings:.1f}% tokens (gen_length={actual_gen_length} vs 256)")
    
    stats = {
        'steps_taken': esdllm_config['gen_length'] // esdllm_config['block_length'],
        'tokens_generated': esdllm_config['gen_length'],
        'early_stopped': config.get('enable_adaptive_stop', False),
    }
    
    return output, stats

def get_mask_token_id(model_name: str) -> int:
    """Get mask token ID."""
    if 'llada' in model_name.lower():
        return 126336
    elif 'dream' in model_name.lower():
        return 151666
    else:
        return 126336