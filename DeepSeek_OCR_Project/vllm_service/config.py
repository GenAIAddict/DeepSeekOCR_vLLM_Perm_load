# TODO: change modes
# Tiny: base_size = 512, image_size = 512, crop_mode = False
# Small: base_size = 640, image_size = 640, crop_mode = False
# Base: base_size = 1024, image_size = 1024, crop_mode = False
# Large: base_size = 1280, image_size = 1280, crop_mode = False
# Gundam: base_size = 1024, image_size = 640, crop_mode = True

BASE_SIZE = 1024
IMAGE_SIZE = 640
CROP_MODE = True
MIN_CROPS= 2
MAX_CROPS= 6 # max:9; If your GPU memory is small, it is recommended to set it to 6.
MAX_CONCURRENCY = 4 # If you have limited GPU memory, lower the concurrency count.
NUM_WORKERS = 64 # image pre-process (resize/padding) workers 
PRINT_NUM_VIS_TOKENS = False
SKIP_REPEAT = True
MODEL_PATH = 'deepseek-ai/DeepSeek-OCR' # change to your model path

# TODO: change INPUT_PATH
# .pdf: run_dpsk_ocr_pdf.py; 
# .jpg, .png, .jpeg: run_dpsk_ocr_image.py; 
# Omnidocbench images path: run_dpsk_ocr_eval_batch.py

INPUT_PATH = '/home/retriv/Downloads/.com.google.Chrome/OCR/Bank Docs/FI_bank_statement.jpg' 
OUTPUT_PATH = '/home/retriv/Downloads/OCR/Output of DeepSeek OCR'

#PROMPT = '<image>\n<|grounding|>Convert the document to markdown.'
PROMPT = 'medical document <image>\n<|grounding|>Convert the document to markdown. and please do not miss any part of the document do a full OCR including the headers and footers'

# PROMPT = '<image>\nFree OCR.'
# TODO commonly used prompts
# document: <image>\n<|grounding|>Convert the document to markdown.
# other image: <image>\n<|grounding|>OCR this image.
# without layouts: <image>\nFree OCR.
# figures in document: <image>\nParse the figure.
# general: <image>\nDescribe this image in detail.
# rec: <image>\nLocate <|ref|>xxxx<|/ref|> in the image.
# receipt: <image>\n<|grounding|>Extract text from this receipt.
# handwritten: <image>\n<|grounding|>Transcribe this handwritten note.
# table: <image>\n<|grounding|>Convert this table to markdown format.
# math: <image>\n<|grounding|>Extract mathematical equations.
# code: <image>\n<|grounding|>OCR this code snippet.
# chart: <image>\n<|grounding|>Analyze and extract data from this chart.
# map: <image>\n<|grounding|>Describe locations on this map.
# multilingual: <image>\n<|grounding|>OCR text in multiple languages.
# invoice: <image>\n<|grounding|>Extract invoice details.
# form: <image>\n<|grounding|>Fill out this form data.
# screenshot: <image>\n<|grounding|>OCR this screenshot.
# diagram: <image>\n<|grounding|>Describe this diagram.
# signature: <image>\n<|grounding|>Verify this signature.
# barcode: <image>\n<|grounding|>Read this barcode.
# qr code: <image>\n<|grounding|>Decode this QR code.
# '先天下之忧而忧'

_TOKENIZER = None


def get_tokenizer():
	"""Lazily load and cache the tokenizer when it is actually needed."""
	global _TOKENIZER
	if _TOKENIZER is None:
		try:
			from transformers import AutoTokenizer
		except ImportError as exc:
			raise ImportError(
				"transformers is required to load the DeepSeek tokenizer. "
				"Please install it in the current environment."
			) from exc
		_TOKENIZER = AutoTokenizer.from_pretrained(
			MODEL_PATH,
			trust_remote_code=True,
		)
	return _TOKENIZER


# Backwards compatibility placeholder. Prefer calling get_tokenizer().
TOKENIZER = None

