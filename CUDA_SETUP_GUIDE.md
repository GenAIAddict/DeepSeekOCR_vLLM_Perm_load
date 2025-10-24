# GPU and CUDA Setup Guide

## Critical: CUDA Environment Variables Ordering

**IMPORTANT**: `CUDA_DEVICE_ORDER` and `CUDA_VISIBLE_DEVICES` MUST be set **BEFORE** importing PyTorch/CUDA libraries.

### Why This Matters
When you have multiple GPUs (e.g., RTX 3050 and RTX 3090), CUDA needs to know how to order them. If you set these variables AFTER importing torch, they won't take effect, and you might end up using the wrong GPU.

### Correct Pattern (Fixed in all scripts)
```python
import os

# Set BEFORE importing torch or any CUDA-dependent libraries
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # Order by physical PCIe slot
os.environ["CUDA_VISIBLE_DEVICES"] = "0"        # Use first GPU
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"  # Memory optimization

# NOW import torch and other libraries
import torch
from vllm import AsyncLLMEngine
```

### Incorrect Pattern (Old approach - DOESN'T WORK)
```python
import torch  # ❌ Too late to set CUDA vars!
import os

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"  # This won't work properly
```

## GPU Selection with PCI_BUS_ID

When you have multiple GPUs, `CUDA_DEVICE_ORDER=PCI_BUS_ID` ensures consistent device ordering based on physical PCIe location, not arbitrary assignment.

### Check Your GPU PCI Ordering
```bash
nvidia-smi -L
# Output example:
# GPU 0: NVIDIA GeForce RTX 3090
# GPU 1: NVIDIA GeForce RTX 3050
```

Then with `CUDA_DEVICE_ORDER=PCI_BUS_ID`:
```bash
CUDA_DEVICE_ORDER=PCI_BUS_ID nvidia-smi
# Shows GPU ordering by physical PCIe slot
```

## Memory Optimization Settings

### 1. `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
- Reduces memory fragmentation
- Allows PyTorch to expand memory segments dynamically
- Prevents premature "out of memory" errors

### 2. `gpu_memory_utilization` Setting
In `AsyncEngineArgs` or `LLM` initialization:
- **0.9**: Aggressive, use ~90% of GPU VRAM (can cause OOM)
- **0.85**: Balanced (recommended for most setups)
- **0.7**: Conservative (for GPUs with limited VRAM)

### 3. `MAX_CONCURRENCY` Setting
In `config.py`:
- **Higher values** = more concurrent requests = more GPU memory needed
- **Lower values** = fewer concurrent requests = less GPU memory
- **Recommended**: 
  - RTX 3090 (24GB): 8-16
  - RTX 3050 (5.65GB): 1-2

## Applied Fixes

All model loading scripts have been updated to properly set CUDA variables:

1. ✅ `custom_vllm_server.py`
2. ✅ `run_dpsk_ocr_image.py`
3. ✅ `run_dpsk_ocr_pdf.py`
4. ✅ `run_dpsk_ocr_eval_batch.py`
5. ✅ `config.py` (reduced MAX_CONCURRENCY from 100 → 4)

## Troubleshooting

### Error: "CUDA out of memory"
**Solution Steps** (in order):
1. Check GPU: `nvidia-smi` - Verify you have the right GPU
2. Reduce `MAX_CONCURRENCY` in `config.py`
3. Lower `gpu_memory_utilization` to 0.7
4. Reduce `max_model_len` from 8192 to 4096
5. Enable model quantization (int8/int4)

### Error: "Detected different devices in the system"
**Solution**: Make sure `CUDA_DEVICE_ORDER=PCI_BUS_ID` is set BEFORE importing torch
- This is already fixed in all scripts!

### All GPUs Showing Same Capacity
**Cause**: CUDA environment variables set AFTER torch import
**Solution**: Ensure variables are set at the very top of the script, before any imports

## Current Configuration

```python
# In custom_vllm_server.py
engine_args = AsyncEngineArgs(
    model=MODEL_PATH,
    max_model_len=8192,          # Max sequence length
    max_num_seqs=MAX_CONCURRENCY, # From config.py (currently 4)
    gpu_memory_utilization=0.85,  # 85% utilization
    tensor_parallel_size=1,
    disable_mm_preprocessor_cache=True,
)
```

```python
# In config.py
MAX_CONCURRENCY = 4  # Reduced from 100 for stability
```

## Quick Start

```bash
# 1. Activate environment
conda activate deepseek_ocr_service

# 2. Run the server (CUDA vars already set in script)
cd DeepSeek_OCR_Project/vllm_service
python custom_vllm_server.py

# 3. In another terminal, run the client
python client_test.py
```

All CUDA environment variables are now handled automatically by the scripts!

