# QUICK START - Standalone Version

## No ES-dLLM Needed!

This version is completely standalone. All speedup logic is built-in.

## Setup (5 minutes)
```bash
# 1. Create conda environment
conda create -n adaptive-mdlm python=3.10 -y
conda activate adaptive-mdlm

# 2. Install dependencies
pip install torch transformers datasets numpy tqdm accelerate

# 3. Verify setup
python check_setup.py
```

## Run Experiments

### Quick Test (2 minutes)
```bash
python scripts/run_evaluation.py \
    --models llada-instruct \
    --benchmarks gsm8k \
    --n_samples 10 \
    --methods vanilla adaptive
```

### Dream on HellaSwag (Maximum Speedup!)
```bash
python scripts/run_evaluation.py \
    --models dream-instruct \
    --benchmarks hellaswag \
    --n_samples 100 \
    --methods vanilla adaptive
```

**Expected: 15-20× speedup!**

## How It Works

The speedup comes from generating fewer tokens:

- **Vanilla**: Generates 256 tokens
- **Adaptive (Dream HellaSwag)**: Generates only 16 tokens (4/64 × 256)
- **Speedup**: 256 / 16 = 16×

This is mathematically equivalent to stopping at step 4 instead of 64.

## Results

Check `results/evaluation_*samples.json` for detailed results.

## Troubleshooting

### "CUDA out of memory"
```bash
python scripts/run_evaluation.py --batch_size 4
```

### "No module named 'src'"
Make sure you're in the project root directory.

## Next Steps

- Test different models: `--models dream-instruct`
- Test different benchmarks: `--benchmarks hellaswag math`
- Adjust sample size: `--n_samples 50`
```

---

## **Directory Structure**

After creating all these files, your structure should be:
```
adaptive-mdlm/  (or adaptive_llm/)
├── check_setup.py
├── QUICKSTART.md
├── scripts/
│   └── run_evaluation.py
├── src/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── task_configs.py
│   ├── evaluation/
│   │   ├── __init__.py
│   │   ├── benchmarks.py
│   │   └── metrics.py
│   ├── models/
│   │   └── __init__.py
│   └── utils/
│       └── __init__.py
└── results/  (will be created automatically)