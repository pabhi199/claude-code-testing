#!/bin/bash

# Exit immediately if any command fails
set -e

VENV_DIR="venv"

echo "============================================="
echo "   Automated Environment Setup Pipeline     "
echo "============================================="

# 1. Reset Phase: Clear existing environment safely
if [ -d "$VENV_DIR" ]; then
    echo "♻️ Found existing environment. Purging '$VENV_DIR'..."
    rm -rf "$VENV_DIR"
fi

# 2. Build Phase: Initialize fresh environment
echo "📦 Initializing clean Python virtual environment..."
python3 -m venv "$VENV_DIR"

# 3. Activation & Link Phase
echo "🔄 Activating environment..."
source "$VENV_DIR/bin/activate"

echo "⚙️ Upgrading foundational core toolchains..."
python -m pip install --upgrade pip setuptools wheel

echo "🛠️ Installing package locally in editable mode..."
pip install -e .

# 4. Verification Phase
echo "🚀 Executing pipeline test suite..."
python main.py

echo "============================================="
echo "   Setup Completed Successfully!             "
echo "============================================="