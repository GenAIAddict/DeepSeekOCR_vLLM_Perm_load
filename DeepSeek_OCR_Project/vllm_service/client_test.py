import requests
import base64
import io
import os
from PIL import Image
import time

# Import paths from config
from config import INPUT_PATH, PROMPT as DEFAULT_PROMPT

# --- 1. Server URL ---
# This must match the port in your custom_vllm_server.py
server_url = "http://localhost:8001/ocr"

# --- 2. Image and Prompt ---
# Use the image path from config.py
IMAGE_PATH = INPUT_PATH

# Use the prompt from config.py (you can override it here if needed)
PROMPT_STR = DEFAULT_PROMPT
# PROMPT_STR = "<image>\nFree OCR."
# PROMPT_STR = "<image>\nParse the figure."

# --- 3. Load and encode image ---
if not os.path.exists(IMAGE_PATH):
    print(f"Error: Image file not found at {IMAGE_PATH}")
    print("Please update INPUT_PATH in config.py to point to a valid image file.")
    print("Or create the image file at the specified path.")
else:
    try:
        print(f"Loading image from: {IMAGE_PATH}")
        image = Image.open(IMAGE_PATH).convert("RGB")
        
        # Convert image to base64 string
        buffered = io.BytesIO()
        image.save(buffered, format="PNG")
        img_base64 = base64.b64encode(buffered.getvalue()).decode("utf-8")

        # --- 4. Prepare request payload ---
        payload = {
            "image_base64": img_base64,
            "prompt": PROMPT_STR
        }

        # --- 5. Send request ---
        print(f"Sending request for '{PROMPT_STR}' to server...")
        start_time = time.time()
        
        # Set a long timeout, as OCR can be slow
        response = requests.post(server_url, json=payload, timeout=300) 
        end_time = time.time()

        print(f"Response received in {end_time - start_time:.2f} seconds.")

        if response.status_code == 200:
            print("\n--- OCR Result ---")
            print(response.json()["text"])
            print("--------------------")
        else:
            # Show error details from the server
            print(f"\n--- Error from server (HTTP {response.status_code}) ---")
            print(response.text)
            print("--------------------")

    except Exception as e:
        print(f"\n--- An error occurred ---")
        print(e)
        print("Please ensure the 'custom_vllm_server.py' is running in another terminal.")
        print("--------------------")
