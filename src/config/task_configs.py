"""
Task-specific configurations based on empirical convergence analysis.
All values from your paper's systematic convergence study.
"""

# Convergence steps from your empirical analysis (Table 2 in paper)
TASK_CONVERGENCE_STEPS = {
    'llada': {
        'math': 36,         # GSM8K: 35.9/64 average convergence
        'commonsense': 30,  # HellaSwag: estimated from 53% waste
        'science': 23,      # ARC-Easy: estimated from 63.9% waste
    },
    'dream': {
        'math': 38,         # GSM8K: 37.7/64 average convergence
        'commonsense': 4,   # HellaSwag: 93.2% waste → ~4 steps
        'science': 10,      # ARC-Easy: 84.4% waste → ~10 steps
    }
}

# Waste percentages from empirical measurements
TASK_WASTE_PERCENTAGES = {
    'llada': {
        'math': 0.432,      # 43.2%
        'commonsense': 0.530,  # 53.0%
        'science': 0.639,   # 63.9%
    },
    'dream': {
        'math': 0.421,      # 42.1%
        'commonsense': 0.932,  # 93.2% - HUGE potential!
        'science': 0.844,   # 84.4%
    }
}


def get_config(method: str = 'adaptive') -> dict:
    """Get configuration for a specific method."""
    # Not used in standalone version, but kept for compatibility
    return {}


def get_expected_convergence_step(
    model_name: str,
    task_type: str,
    difficulty: str = 'medium'
) -> int:
    """
    Get expected convergence step based on empirical data.
    
    Args:
        model_name: 'llada' or 'dream'
        task_type: 'math', 'commonsense', or 'science'
        difficulty: 'easy', 'medium', or 'hard'
        
    Returns:
        Expected convergence step (out of 64)
    """
    model = model_name.lower()
    return TASK_CONVERGENCE_STEPS.get(model, {}).get(task_type, 32)