import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple

BBox = Tuple[int, int, int, int]

# ---------- INPUT / OUTPUT PATHS ----------

INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/Pages/image.png"
)

OUTPUT_BASE_DIR = Path(
    "/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches/Pictures/LayoutBlocks"
)


# ---------- PARAMS (FROM YOUR LAB TUNING) ----------

# Threshold: you liked ~253, i.e. very strong “text vs background” split
THRESH_VALUE = 253

# Kernel size relative to image size (so it scales to other dappim)
# From your ~14px / ~12px at current resolution; tweak later if needed
KERNEL_W_RATIO = 0.008   # ~0.8% of image width
KERNEL_H_RATIO = 0.006   # ~0.6% of image height

MORPH_ITERATIONS = 1

# We keep only fairly big blocks (>= 1% of page area)
MIN_AREA_RATIO = 0.01


# ---------- HELPERS ----------

def load_image(path: str, max_dim: int = 2200) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def binarize_inverted(gray: np.ndarray, thresh: int = THRESH_VALUE) -> np.ndarray:
    """
    Return a binary image with white text / shapes on black background.
    """
    if thresh <= 0 or thresh >= 255:
        # Just to be safe, allow Otsu if you ever set THRESH_VALUE=0
        _, bw_inv = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, bw_inv = cv2.threshold(gray, thresh, 255, cv2.THRESH_BINARY_INV)
    return bw_inv


def find_layout_blocks(mask: np.ndarray) -> List[BBox]:
    """
    Given a morphology mask (white = blob regions),
    find big, top-level rectangular blocks.
    """
    h, w = mask.shape
    page_area = w * h
    min_area = MIN_AREA_RATIO * page_area

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    blocks: List[BBox] = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch

        if area < min_area:
            continue
        if area > 0.95 * page_area:
            # ignore “whole page” blob if it appears
            continue

        blocks.append((x, y, cw, ch))

    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks


def draw_boxes(img: np.ndarray, boxes: List[BBox]) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    return out


# ---------- MAIN PIPELINE ----------

def main():
    img = load_image(str(INPUT_IMAGE_PATH))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # 1) threshold -> binary (white text) mask
    bw_inv = binarize_inverted(gray, THRESH_VALUE)

    # 2) morphology CLOSE with tuned kernel
    kw = max(1, int(W * KERNEL_W_RATIO))
    kh = max(1, int(H * KERNEL_H_RATIO))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))

    morph = cv2.morphologyEx(
        bw_inv,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=MORPH_ITERATIONS
    )

    # 3) find big layout blocks from morph mask
    blocks = find_layout_blocks(morph)
    print(f"Found {len(blocks)} layout blocks")

    # 4) ensure output dirs exist
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    page_name = Path(INPUT_IMAGE_PATH).stem
    page_dir = OUTPUT_BASE_DIR / page_name
    crops_dir = page_dir / "blocks"
    page_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    # 5) save debug overlay
    debug = draw_boxes(img, blocks)
    debug_path = page_dir / f"{page_name}_layout_blocks.png"
    cv2.imwrite(str(debug_path), debug)
    print(f"Saved layout debug: {debug_path}")

    # 6) save block crops + JSON
    regions = []
    for idx, (x, y, w, h) in enumerate(blocks):
        crop = img[y:y + h, x:x + w]
        crop_path = crops_dir / f"block_{idx:02d}.png"
        cv2.imwrite(str(crop_path), crop)

        regions.append(
            {
                "id": idx,
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "type": "unknown",  # to be filled later (Gemara / Rashi / Tosfos / ...)
                "crop_path": str(crop_path),
            }
        )

    layout = {
        "page_name": page_name,
        "image_path": str(INPUT_IMAGE_PATH),
        "blocks": regions,
        "params": {
            "thresh": THRESH_VALUE,
            "kernel_w_ratio": KERNEL_W_RATIO,
            "kernel_h_ratio": KERNEL_H_RATIO,
            "morph_iterations": MORPH_ITERATIONS,
            "min_area_ratio": MIN_AREA_RATIO,
        },
    }

    json_path = page_dir / f"{page_name}_layout_blocks.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)

    print(f"Saved layout JSON: {json_path}")
    print(f"Block crops in: {crops_dir}")


if __name__ == "__main__":
    main()