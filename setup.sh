#!/bin/bash

set -e

echo "======================================"
echo "Setting up Adaptive MDLM Environment"
echo "======================================"

# Get the directory of the script
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
cd "$SCRIPT_DIR"

# Check if ES-dLLM exists
if [ ! -d "../ES-dLLM" ]; then
    echo "ES-dLLM not found. Cloning repository..."
    cd ..
    git clone https://github.com/zhuzj19/ES-dLLM.git
    echo "✓ ES-dLLM cloned"
    cd "$SCRIPT_DIR"
else
    echo "✓ ES-dLLM already exists"
fi

# Create necessary directories
echo "Creating project directories..."
mkdir -p results
mkdir -p src/models
mkdir -p src/evaluation
mkdir -p src/config
mkdir -p src/utils
mkdir -p scripts

# Create __init__.py files
touch src/__init__.py
touch src/models/__init__.py
touch src/evaluation/__init__.py
touch src/config/__init__.py
touch src/utils/__init__.py

echo "✓ Project structure created"

# Check if conda is available
if command -v conda &> /dev/null; then
    echo ""
    echo "Conda detected. You can create the environment with:"
    echo "  conda env create -f environment.yml"
    echo "  conda activate adaptive-mdlm"
else
    echo ""
    echo "Conda not found. Using pip instead..."
    if [ ! -d "venv" ]; then
        python -m venv venv
        echo "✓ Virtual environment created"
    fi
    
    echo "Activating virtual environment..."
    source venv/bin/activate || . venv/Scripts/activate
    
    echo "Installing dependencies..."
    pip install -r requirements.txt
    echo "✓ Dependencies installed"
fi

echo ""
echo "======================================"
echo "Setup Complete!"
echo "======================================"
echo ""
echo "Next steps:"
echo "1. Activate the environment:"
echo "     conda activate adaptive-mdlm"
echo "     # OR"
echo "     source venv/bin/activate"
echo ""
echo "2. Run quick test:"
echo "     python scripts/run_evaluation.py --n_samples 10 --methods esdllm adaptive"
echo ""
echo "3. Run full evaluation:"
echo "     python scripts/run_evaluation.py --n_samples 100"
echo ""
