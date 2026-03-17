#!/usr/bin/env python3
"""
Diagnostic script to verify standalone setup.
"""

import sys
import os

print("="*70)
print("STANDALONE ADAPTIVE MDLM DIAGNOSTIC CHECK")
print("="*70)

# Check current directory
current_dir = os.path.abspath(os.getcwd())
print(f"\n1. Current directory: {current_dir}")

# Check Python packages
print("\n2. Testing Python packages...")

try:
    import torch
    print(f"   ✓ PyTorch {torch.__version__}")
    cuda_available = torch.cuda.is_available()
    print(f"   ✓ CUDA available: {cuda_available}")
    if cuda_available:
        print(f"   ✓ GPU count: {torch.cuda.device_count()}")
except Exception as e:
    print(f"   ✗ PyTorch error: {e}")
    sys.exit(1)

try:
    from transformers import AutoTokenizer
    print("   ✓ Transformers installed")
except Exception as e:
    print(f"   ✗ Transformers error: {e}")
    sys.exit(1)

try:
    from datasets import load_dataset
    print("   ✓ Datasets installed")
except Exception as e:
    print(f"   ✗ Datasets error: {e}")
    sys.exit(1)

try:
    import numpy as np
    print("   ✓ NumPy installed")
except Exception as e:
    print(f"   ✗ NumPy error: {e}")
    sys.exit(1)

try:
    from tqdm import tqdm
    print("   ✓ tqdm installed")
except Exception as e:
    print(f"   ✗ tqdm error: {e}")
    sys.exit(1)

# Check our modules
print("\n3. Testing standalone modules...")

try:
    from src.config.task_configs import get_expected_convergence_step
    print("   ✓ Can import task_configs")
    
    # Test it
    step = get_expected_convergence_step('dream', 'commonsense')
    print(f"   ✓ Dream commonsense expected step: {step} (should be 4)")
except Exception as e:
    print(f"   ✗ Cannot import task_configs: {e}")
    sys.exit(1)

try:
    from src.evaluation.benchmarks import check_accuracy
    print("   ✓ Can import benchmarks")
except Exception as e:
    print(f"   ✗ Cannot import benchmarks: {e}")
    sys.exit(1)

try:
    from src.evaluation.metrics import compute_speedup
    print("   ✓ Can import metrics")
except Exception as e:
    print(f"   ✗ Cannot import metrics: {e}")
    sys.exit(1)

# Check file structure
print("\n4. Checking file structure...")

required_files = [
    'scripts/run_evaluation.py',
    'src/config/task_configs.py',
    'src/evaluation/benchmarks.py',
    'src/evaluation/metrics.py',
]

all_exist = True
for filepath in required_files:
    exists = os.path.exists(filepath)
    status = "✓" if exists else "✗"
    print(f"   {status} {filepath}")
    if not exists:
        all_exist = False

if not all_exist:
    print("\n   ⚠️  Some files are missing. Make sure you've created all the files.")
    sys.exit(1)

print("\n" + "="*70)
print("DIAGNOSTIC COMPLETE - ALL CHECKS PASSED!")
print("="*70)

print("\n✅ You're ready to run experiments!")
print("\nQuick test:")
print("  python scripts/run_evaluation.py \\")
print("      --models llada-instruct \\")
print("      --benchmarks gsm8k \\")
print("      --n_samples 10 \\")
print("      --methods vanilla adaptive")

print("\nFor maximum speedup (Dream on HellaSwag):")
print("  python scripts/run_evaluation.py \\")
print("      --models dream-instruct \\")
print("      --benchmarks hellaswag \\")
print("      --n_samples 100 \\")
print("      --methods vanilla adaptive")