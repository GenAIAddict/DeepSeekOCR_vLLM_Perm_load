#!/bin/bash

# DeepSeek OCR vLLM Service - Environment Setup Script
# This script sets up a conda environment with all necessary dependencies

set -e  # Exit on error

echo "=========================================="
echo "DeepSeek OCR vLLM Service Environment Setup"
echo "=========================================="
echo ""

# Configuration
CONDA_ENV_NAME="deepseek_ocr_service"
PYTHON_VERSION="3.10"

# Step 1: Create a new conda environment
echo "[1/7] Creating conda environment '${CONDA_ENV_NAME}' with Python ${PYTHON_VERSION}..."
conda create -n ${CONDA_ENV_NAME} python=${PYTHON_VERSION} -y

echo ""
echo "[2/7] Activating conda environment..."
# Source conda initialization
eval "$(conda shell.bash hook)"
conda activate ${CONDA_ENV_NAME}

echo ""
echo "[3/7] Installing PyTorch with CUDA 11.8 support..."
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu118

echo ""
echo "[4/7] Installing vLLM..."
pip install vllm==0.8.5

echo ""
echo "[5/7] Installing core dependencies from requirements..."
pip install transformers==4.46.3 tokenizers==0.20.3 PyMuPDF img2pdf einops easydict addict Pillow numpy

echo ""
echo "[6/7] Installing FastAPI and server dependencies..."
pip install fastapi "uvicorn[standard]" requests

echo ""
echo "[7/7] Installing flash-attn..."
pip install flash-attn==2.7.3 --no-build-isolation

echo ""
echo "=========================================="
echo "Setup Complete!"
echo "=========================================="
echo ""
echo "To activate the environment, run:"
echo "  conda activate ${CONDA_ENV_NAME}"
echo ""
echo "To deactivate the environment, run:"
echo "  conda deactivate"
echo ""
echo "=========================================="
echo "Important Environment Variables:"
echo "=========================================="
echo "Before running the OCR scripts, set these environment variables:"
echo "  export CUDA_DEVICE_ORDER=PCI_BUS_ID"
echo "  export CUDA_VISIBLE_DEVICES=0  # or your GPU device index"
echo ""
echo "You can add these to your .bashrc or set them before running the scripts."
echo ""
