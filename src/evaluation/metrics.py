"""
Metrics computation for evaluation.
"""

import numpy as np
from typing import List, Dict


def compute_metrics(
    correct_list: List[bool],
    times_list: List[float],
    gen_length: int,
    method_name: str
) -> Dict:
    """
    Compute evaluation metrics.
    
    Args:
        correct_list: List of correctness booleans
        times_list: List of generation times per sample
        gen_length: Generation length in tokens
        method_name: Name of method
        
    Returns:
        Dictionary of metrics
    """
    accuracy = np.mean(correct_list) * 100
    avg_time = np.mean(times_list)
    tps = gen_length / avg_time if avg_time > 0 else 0
    
    return {
        'method': method_name,
        'accuracy': accuracy,
        'avg_time': avg_time,
        'tps': tps,
        'total': len(correct_list),
        'correct': sum(correct_list),
        'std_time': np.std(times_list),
    }


def compute_speedup(baseline_time: float, method_time: float) -> float:
    """Compute speedup relative to baseline."""
    if method_time == 0:
        return 1.0
    return baseline_time / method_time