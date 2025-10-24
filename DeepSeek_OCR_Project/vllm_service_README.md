# DeepSeek-OCR vLLM Service

This project serves the DeepSeek-OCR model as a persistent FastAPI service using vLLM.

## How to Run

1.  **Activate Environment**:
    ```bash
    conda activate deepseek_ocr_service
    ```

2.  **Navigate to Service Directory**:
    ```bash
    cd DeepSeek_OCR_Project/vllm_service
    ```

3.  **Run the Server**:
    Open a terminal and run:
    ```bash
    python custom_vllm_server.py
    ```
    Wait for the model to load. The server will be running at `http://localhost:8001`.
    
    **Note**: The server automatically sets CUDA environment variables for optimal GPU usage:
    - Uses GPU 0 (RTX 3090) by default
    - Sets `CUDA_DEVICE_ORDER=PCI_BUS_ID` before importing PyTorch
    - Enables memory optimization with `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`
    
    If you need to use a different GPU, edit `CUDA_VISIBLE_DEVICES` in `custom_vllm_server.py`.

4.  **Run the Client**:
    Open a **second terminal** (keep the server running) and run:
    ```bash
    # Make sure you are in the vllm_service directory
    python client_test.py
    ```
    This will send your test image to the server and print the OCR results.
    
    **Note**: The client automatically uses the `INPUT_PATH` and `PROMPT` from `config.py`.
    Make sure your test image exists at the path specified in `config.py`.

5.  **Generate Full Artifacts (legacy output)**:
    If you want the annotated image, markdown files, and cropped assets produced by the
    original `run_dpsk_ocr_image.py`, run the new client-side script while the server is
    running:
    ```bash
    python run_dpsk_ocr_image_service.py
    ```
    This script calls the FastAPI service, then reproduces the legacy post-processing in
    `OUTPUT_PATH` from `config.py` (including `result.mmd`, `result_with_boxes.jpg`, and
    cropped images under `images/`).
