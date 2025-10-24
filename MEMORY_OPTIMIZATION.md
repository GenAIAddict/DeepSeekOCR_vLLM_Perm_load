# GPU Memory Optimization Guide

## Problem
You encountered a CUDA Out of Memory error when running the model because:
1. **Wrong GPU selected**: Using GPU 1 (RTX 3050 with 5.65 GB) instead of GPU 0 (RTX 3090)
2. **Too high concurrency**: `MAX_CONCURRENCY = 100` was allocating too many sequences at once
3. **High memory utilization**: `gpu_memory_utilization = 0.9` was too aggressive

## Solutions Implemented

### 1. GPU Selection - `custom_vllm_server.py`
**Changed**: `CUDA_VISIBLE_DEVICES = '1'` → `'0'`
- Use GPU 0 (RTX 3090) which has significantly more VRAM than GPU 1 (RTX 3050)
- If you need to use RTX 3050, change it back to `'1'` but expect performance limitations

### 2. Memory Allocation Config
**Added**: `PYTORCH_CUDA_ALLOC_CONF = "expandable_segments:True"`
- Enables memory fragmentation reduction for PyTorch
- Allows PyTorch to expand reserved memory segments when needed
- Prevents premature OOM errors

### 3. Concurrency Reduction - `config.py`
**Changed**: `MAX_CONCURRENCY = 100` → `4`
- Maximum concurrent requests that can be processed simultaneously
- Lower values = less GPU memory needed for KV cache
- Adjust based on your needs (range: 1-10 is safe for RTX 3090)

### 4. Memory Utilization - `custom_vllm_server.py`
**Changed**: `gpu_memory_utilization = 0.9` → `0.85`
- More conservative memory allocation
- Leaves headroom for dynamic allocations and fragmentation

## Recommendations

### For RTX 3090 (24GB VRAM):
```python
gpu_memory_utilization=0.85
MAX_CONCURRENCY=8-16
```

### For RTX 3050 (5.65GB VRAM):
```python
gpu_memory_utilization=0.7
MAX_CONCURRENCY=1-2
# Also consider using int8 quantization to reduce model size
```

## Testing the Fix

Run the server with the new settings:
```bash
cd DeepSeek_OCR_Project/vllm_service
python custom_vllm_server.py
```

## Additional Optimization Options

If you still encounter OOM errors, try these:

1. **Reduce batch size** - Lower `max_num_seqs` in `AsyncEngineArgs`
2. **Enable quantization** - Use int8 or int4 quantization to reduce model size
3. **Reduce sequence length** - Lower `max_model_len=8192` to a smaller value like 4096
4. **Enable prefix caching** - Set `enable_prefix_caching=True` if using repeated prompts

## GPU Comparison

| GPU | VRAM | Recommended Setup |
|-----|------|-------------------|
| RTX 3090 | 24 GB | MAX_CONCURRENCY=8-16, util=0.85 |
| RTX 4090 | 24 GB | MAX_CONCURRENCY=16-32, util=0.9 |
| RTX 3050 | 5.65 GB | MAX_CONCURRENCY=1-2, util=0.7 |
| A100 | 40 GB | MAX_CONCURRENCY=32+, util=0.9 |

