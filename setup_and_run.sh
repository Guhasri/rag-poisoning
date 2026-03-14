#!/usr/bin/env bash
# One-command setup and run for M-RAG pipeline.
# Usage: ./setup_and_run.sh   or   bash setup_and_run.sh

set -e
cd "$(dirname "$0")"

echo "=== M-RAG: Setup and Run ==="

# Create venv if missing
if [ ! -d "venv" ]; then
  echo "Creating virtual environment..."
  python3 -m venv venv
fi

# Install into venv (use venv's python/pip directly so it works regardless of shell aliases)
echo "Installing dependencies into venv..."
venv/bin/python -m pip install -q --upgrade pip
venv/bin/python -m pip install -q -r requirements.txt || venv/bin/python -m pip install -q --trusted-host pypi.org --trusted-host files.pythonhosted.org -r requirements.txt

# Check Ollama
if ! command -v ollama &> /dev/null; then
  echo "Warning: 'ollama' not found in PATH. Install from https://ollama.com and run: ollama pull qwen2.5-coder"
else
  echo "Checking Ollama and qwen2.5-coder..."
  if ! ollama list 2>/dev/null | grep -q qwen2.5-coder; then
    echo "Pulling qwen2.5-coder (this may take a while)..."
    ollama pull qwen2.5-coder || true
  fi
fi

echo ""
echo "Running pipeline..."
venv/bin/python run.py
