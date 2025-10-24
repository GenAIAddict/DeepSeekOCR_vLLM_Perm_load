import base64
import io
import os
import re
import sys
import time
from pathlib import Path
from typing import List, Tuple

import numpy as np
import requests
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm

from config import INPUT_PATH, OUTPUT_PATH, PROMPT

SERVER_URL = os.environ.get("DEEPSEEK_OCR_SERVER", "http://localhost:8001/ocr")


def load_image(image_path: str) -> Image.Image:
    try:
        image = Image.open(image_path)
        return ImageOps.exif_transpose(image)
    except Exception as exc:
        print(f"Failed to load image with EXIF correction: {exc}")
        return Image.open(image_path)


def re_match(text: str) -> Tuple[List[str], List[str], List[str]]:
    pattern = r'(<\|ref\|>(.*?)<\|/ref\|><\|det\|>(.*?)<\|/det\|>)'
    matches = re.findall(pattern, text, re.DOTALL)

    matches_image = []
    matches_other = []
    for match in matches:
        block = match[0]
        if '<|ref|>image<|/ref|>' in block:
            matches_image.append(block)
        else:
            matches_other.append(block)
    return matches, matches_image, matches_other


def extract_coordinates_and_label(ref_text: Tuple[str, str, str], image_width: int, image_height: int):
    try:
        label_type = ref_text[1]
        cor_list = eval(ref_text[2])  # noqa: S307 - legacy format from model output
    except Exception as exc:
        print(f"Failed to parse reference block: {exc}")
        return None
    return label_type, cor_list


def draw_bounding_boxes(image: Image.Image, refs: List[Tuple[str, str, str]]) -> Image.Image:
    image_width, image_height = image.size
    img_draw = image.copy()
    draw = ImageDraw.Draw(img_draw)

    overlay = Image.new('RGBA', img_draw.size, (0, 0, 0, 0))
    draw_overlay = ImageDraw.Draw(overlay)
    font = ImageFont.load_default()

    img_idx = 0
    for ref in refs:
        try:
            result = extract_coordinates_and_label(ref, image_width, image_height)
            if not result:
                continue
            label_type, points_list = result
            color = (
                np.random.randint(0, 200),
                np.random.randint(0, 200),
                np.random.randint(0, 255),
            )
            translucent = color + (20,)

            for points in points_list:
                x1, y1, x2, y2 = points
                x1 = int(x1 / 999 * image_width)
                y1 = int(y1 / 999 * image_height)
                x2 = int(x2 / 999 * image_width)
                y2 = int(y2 / 999 * image_height)

                if label_type == 'image':
                    try:
                        cropped = image.crop((x1, y1, x2, y2))
                        cropped.save(f"{OUTPUT_PATH}/images/{img_idx}.jpg")
                        img_idx += 1
                    except Exception as exc:
                        print(f"Failed to save cropped image: {exc}")

                try:
                    width = 4 if label_type == 'title' else 2
                    draw.rectangle([x1, y1, x2, y2], outline=color, width=width)
                    draw_overlay.rectangle([x1, y1, x2, y2], fill=translucent)

                    text_bbox = draw.textbbox((0, 0), label_type, font=font)
                    text_w = text_bbox[2] - text_bbox[0]
                    text_h = text_bbox[3] - text_bbox[1]
                    text_x = x1
                    text_y = max(0, y1 - text_h)
                    draw.rectangle(
                        [text_x, text_y, text_x + text_w, text_y + text_h],
                        fill=(255, 255, 255, 30),
                    )
                    draw.text((text_x, text_y), label_type, font=font, fill=color)
                except Exception as exc:
                    print(f"Failed to draw annotation: {exc}")
        except Exception as exc:
            print(f"Skipping malformed reference: {exc}")

    img_draw.paste(overlay, (0, 0), overlay)
    return img_draw


def process_image_with_refs(image: Image.Image, ref_texts: List[Tuple[str, str, str]]) -> Image.Image:
    return draw_bounding_boxes(image, ref_texts)


def call_service(encoded_image: str, prompt: str) -> str:
    payload = {
        "image_base64": encoded_image,
        "prompt": prompt,
    }
    start = time.time()
    response = requests.post(SERVER_URL, json=payload, timeout=300)
    elapsed = time.time() - start
    if response.status_code != 200:
        raise RuntimeError(
            f"Server returned HTTP {response.status_code}: {response.text}"
        )
    print(f"Response received in {elapsed:.2f} seconds.")
    data = response.json()
    return data.get("text", "")


def encode_image_to_base64(image: Image.Image) -> str:
    with io.BytesIO() as buffer:
        image.save(buffer, format="PNG")
        return base64.b64encode(buffer.getvalue()).decode("utf-8")


def ensure_output_dirs():
    Path(OUTPUT_PATH).mkdir(parents=True, exist_ok=True)
    Path(OUTPUT_PATH, "images").mkdir(parents=True, exist_ok=True)


def save_results(outputs: str, original_image: Image.Image):
    with open(Path(OUTPUT_PATH, "result_ori.mmd"), "w", encoding="utf-8") as fh:
        fh.write(outputs)

    matches_ref, matches_images, matches_other = re_match(outputs)
    annotated = process_image_with_refs(original_image.copy(), matches_ref)

    for idx, match in enumerate(tqdm(matches_images, desc="image")):
        outputs = outputs.replace(match, f"![](images/{idx}.jpg)\n")

    for match in tqdm(matches_other, desc="other"):
        outputs = (
            outputs.replace(match, "")
            .replace("\\coloneqq", ":=")
            .replace("\\eqqcolon", "=:")
        )

    with open(Path(OUTPUT_PATH, "result.mmd"), "w", encoding="utf-8") as fh:
        fh.write(outputs)

    if 'line_type' in outputs:
        try:
            import matplotlib.pyplot as plt
            from matplotlib.patches import Circle

            data = eval(outputs)
            lines = data['Line']['line']
            line_type = data['Line']['line_type']
            endpoints = data['Line']['line_endpoint']

            fig, ax = plt.subplots(figsize=(3, 3), dpi=200)
            ax.set_xlim(-15, 15)
            ax.set_ylim(-15, 15)

            for idx, line in enumerate(lines):
                try:
                    p0 = eval(line.split(' -- ')[0])
                    p1 = eval(line.split(' -- ')[-1])
                    style = line_type[idx]
                    kwargs = {"linewidth": 0.8, "color": "k"}
                    ax.plot([p0[0], p1[0]], [p0[1], p1[1]], **kwargs)
                    ax.scatter(p0[0], p0[1], s=5, color="k")
                    ax.scatter(p1[0], p1[1], s=5, color="k")
                except Exception:
                    continue

            for endpoint in endpoints:
                label, coords = endpoint.split(': ')
                x, y = eval(coords)
                ax.annotate(label, (x, y), xytext=(1, 1), textcoords='offset points', fontsize=5)

            if 'Circle' in data:
                centers = data['Circle']['circle_center']
                radius = data['Circle']['radius']
                for center, r in zip(centers, radius):
                    center_point = eval(center.split(': ')[1])
                    circle = Circle(center_point, radius=r, fill=False, edgecolor='black', linewidth=0.8)
                    ax.add_patch(circle)

            plt.savefig(Path(OUTPUT_PATH, "geo.jpg"))
            plt.close()
        except Exception as exc:
            print(f"Failed to render geometry figure: {exc}")

    annotated.save(Path(OUTPUT_PATH, "result_with_boxes.jpg"))
    print(f"Saved outputs under: {OUTPUT_PATH}")


def main():
    ensure_output_dirs()

    image_path = INPUT_PATH
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"INPUT_PATH not found: {image_path}")

    image = load_image(image_path).convert('RGB')
    encoded = encode_image_to_base64(image)

    print(f"Sending image '{image_path}' to {SERVER_URL}")
    outputs = call_service(encoded, PROMPT)

    if not outputs:
        print("Server returned empty output.")
        sys.exit(1)

    save_results(outputs, image)


if __name__ == "__main__":
    main()
