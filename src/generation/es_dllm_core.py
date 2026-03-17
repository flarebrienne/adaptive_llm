"""
ES-dLLM wrapper - uses the actual ES-dLLM generate.py
"""

import torch
from typing import Dict, Tuple, Optional
import sys
import os


def find_esdllm():
    """Search for ES-dLLM in common locations."""
    possible_paths = [
        os.path.expanduser('~/ES-dLLM'),
        '/home/cc/ES-dLLM',
        os.path.join(os.path.dirname(__file__), '../../../ES-dLLM'),
        '/root/ES-dLLM',
    ]
    
    for path in possible_paths:
        abs_path = os.path.abspath(path)
        if os.path.exists(abs_path) and os.path.exists(os.path.join(abs_path, 'generate.py')):
            return abs_path
    return None


# Add ES-dLLM to path
esdllm_path = find_esdllm()
if esdllm_path and esdllm_path not in sys.path:
    sys.path.insert(0, esdllm_path)

# Try to import
try:
    from generate import batch_generate as esdllm_batch_generate
    ESDLLM_AVAILABLE = True
    print(f"✓ ES-dLLM loaded from: {esdllm_path}")
except ImportError as e:
    ESDLLM_AVAILABLE = False
    print(f"⚠ WARNING: Could not import ES-dLLM: {e}")


def batch_generate(
    model,
    prompt_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    config: Dict
) -> Tuple[torch.Tensor, Dict]:
    """
    Wrapper around ES-dLLM's actual batch_generate.
    """
    if not ESDLLM_AVAILABLE:
        raise ImportError(
            "ES-dLLM not available!\n"
            f"Searched: {esdllm_path}\n"
            "Please run: git clone https://github.com/zhuzj19/ES-dLLM.git ~/ES-dLLM"
        )
    
    # Convert our config to ES-dLLM format
    esdllm_config = {
        'gen_length': config.get('gen_length', 256),
        'block_length': config.get('block_length', 64),
        'temperature': config.get('temperature', 0.0),
        'cfg_scale': 0.0,
        'use_kvcache': True,  # ES-dLLM requires KV cache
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
    
    # Add ES-dLLM specific settings
    if config.get('use_esdllm', False):
        proportion_steps = config.get('proportion_steps', [(1.0, 0)])
        block_update_freq = config.get('block_update_freq', 64)
        
        print(f"    [DEBUG] ES-dLLM activated:")
        print(f"      proportion_steps: {proportion_steps}")
        print(f"      block_update_freq: {block_update_freq}")
        
        esdllm_config.update({
            'ESdLLM_mode': config.get('ESdLLM_mode', 'HiddenState'),
            'importance_score_alpha': config.get('importance_score_alpha', 0.5),
            'proportion_steps': proportion_steps,
            'block_update_freq': block_update_freq,
            'prompt_update_freq': config.get('prompt_update_freq', 64),
        })
    else:
        esdllm_config['ESdLLM_mode'] = None
        print(f"    [DEBUG] Vanilla mode (no ES-dLLM)")


    
    # Call ES-dLLM's actual batch_generate
    output, gen_info = esdllm_batch_generate(
        model,
        prompt_ids,
        attention_mask,
        esdllm_config
    )
    
    # Create stats
    stats = {
        'steps_taken': esdllm_config['gen_length'] // esdllm_config['block_length'],
        'tokens_generated': esdllm_config['gen_length'],
        'early_stopped': config.get('enable_adaptive_stop', False) and (config.get('gen_length', 256) < 256),
    }
    
    return output, stats

def get_mask_token_id(model_name: str) -> int:
    """Get mask token ID for model."""
    if 'llada' in model_name.lower():
        return 126336
    elif 'dream' in model_name.lower():
        return 151666
    else:
        return 126336