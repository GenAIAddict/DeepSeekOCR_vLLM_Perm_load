import asyncio
import base64
import io
import os

# --- MUST SET CUDA ENV VARS BEFORE IMPORTING TORCH ---
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
os.environ["CUDA_VISIBLE_DEVICES"] = "1"  # RTX 3090 is at index 1
os.environ['VLLM_USE_V1'] = '0'
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import torch
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from PIL import Image
import uvicorn
import time

# --- Imports from your project files ---
from vllm import AsyncLLMEngine, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.model_executor.models.registry import ModelRegistry

# Your custom model, processor, and config
from deepseek_ocr import DeepseekOCRForCausalLM
from process.image_process import DeepseekOCRProcessor
from process.ngram_norepeat import NoRepeatNGramLogitsProcessor
from config import (
    MODEL_PATH, 
    MAX_CONCURRENCY, 
    CROP_MODE, 
    PROMPT as DEFAULT_PROMPT
)

# --- 1. Register the custom model ---
print("Registering custom model 'DeepseekOCRForCausalLM'...")
ModelRegistry.register_model("DeepseekOCRForCausalLM", DeepseekOCRForCausalLM)

# --- 2. Define Request/Response Models ---
class OCRRequest(BaseModel):
    image_base64: str
    prompt: str = DEFAULT_PROMPT
    # You could add other sampling params here if you want

class OCRResponse(BaseModel):
    text: str

# --- 3. Initialize vLLM Engine ---
print(f"Initializing vLLM AsyncEngine from model: {MODEL_PATH}...")
# Set CUDA-specific env vars
if torch.version.cuda == '11.8':
    os.environ["TRITON_PTXAS_PATH"] = "/usr/local/cuda-11.8/bin/ptxas"


engine_args = AsyncEngineArgs(
    model=MODEL_PATH,
    # This tells vLLM to use your registered model
    hf_overrides={"architectures": ["DeepseekOCRForCausalLM"]},
    trust_remote_code=True,
    max_model_len=8192,
    max_num_seqs=MAX_CONCURRENCY,
    gpu_memory_utilization=0.85,  # Reduced from 0.9 to prevent OOM
    tensor_parallel_size=1,
    block_size=256,
    enforce_eager=False,
    swap_space=0,
    disable_mm_preprocessor_cache=True, # From run_dpsk_ocr_pdf.py
)
engine = AsyncLLMEngine.from_engine_args(engine_args)

# --- 4. Define Sampling Params (with your custom processor) ---
# Whitelist tokens for <td> and </td> from your pdf script
print("Setting up LogitsProcessors and SamplingParams...")
logits_processors = [NoRepeatNGramLogitsProcessor(
    ngram_size=20, 
    window_size=50, 
    whitelist_token_ids={128821, 128822}
)]

sampling_params = SamplingParams(
    temperature=0.0,
    max_tokens=8192,
    logits_processors=logits_processors,
    skip_special_tokens=False,
    include_stop_str_in_output=True,
)

# --- 5. Initialize Processor ---
# This is needed to process the image *before* sending to the engine
print("Initializing DeepseekOCRProcessor...")
processor = DeepseekOCRProcessor()

# --- 6. Initialize FastAPI App ---
app = FastAPI(title="DeepSeek-OCR Server")
request_id_counter = 0

print("\n--- vLLM Engine initialized. Starting FastAPI server ---")

@app.post("/ocr", response_model=OCRResponse)
async def perform_ocr(request: OCRRequest):
    """
    Receives an image and prompt, performs OCR, and returns the text.
    """
    global request_id_counter
    try:
        start_time = time.time()
        
        # --- 7. Process Input ---
        # Decode image
        image_data = base64.b64decode(request.image_base64)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        
        # Process image using your project's processor
        # This creates the special multi_modal_data format
        image_features = processor.tokenize_with_images(
            images=[image], 
            bos=True, 
            eos=True, 
            cropping=CROP_MODE
        )
        
        # Prepare vLLM request
        request_id = f"req-{request_id_counter}"
        request_id_counter += 1
        
        # Use the prompt from the request
        vllm_request = {
            "prompt": request.prompt,
            "multi_modal_data": {"image": image_features},
        }

        # --- 8. Generate ---
        results_generator = engine.generate(vllm_request, sampling_params, request_id)
        
        # Get the final result
        final_output = None
        async for request_output in results_generator:
            final_output = request_output
        
        if final_output is None or not final_output.outputs:
            raise HTTPException(status_code=500, detail="Model generation failed")

        result_text = final_output.outputs[0].text
        
        # --- 9. Return Result ---
        # Clean up the end-of-sentence token if it appears
        if '<｜end of sentence｜>' in result_text:
            result_text = result_text.replace('<｜end of sentence｜>', '')
            
        end_time = time.time()
        print(f"Processed request {request_id} in {end_time - start_time:.2f} seconds.")
        
        return OCRResponse(text=result_text)

    except Exception as e:
        print(f"Error during OCR processing: {e}")
        torch.cuda.empty_cache()
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == "__main__":
    print("Starting DeepSeek-OCR vLLM server on http://localhost:8001")
    uvicorn.run(app, host="0.0.0.0", port=8001)
