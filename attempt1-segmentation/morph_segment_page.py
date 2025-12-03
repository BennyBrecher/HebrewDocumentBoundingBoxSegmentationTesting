import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


# ---------- PATHS ----------

INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/Pages/image.png"
)

# Output base dir for debug + crops + json
OUTPUT_BASE_DIR = Path(
    "/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches/Pictures/ROIs"
)


# ---------- TUNED PARAMETERS (FROM YOUR GUI) ----------

HORIZ_KERNEL_WIDTH_RATIO = 0.013   # kw
MIN_AREA_RATIO = 0.0001            # minArea
MIN_HEIGHT_RATIO = 0.007           # minH


# ---------- I/O & PREPROCESSING ----------

def load_image(path: str, max_dim: int = 2200) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def preprocess_for_morph(img: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def binarize(gray: np.ndarray) -> np.ndarray:
    bw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_MEAN_C,
        cv2.THRESH_BINARY,
        31,
        10,
    )
    return bw


# ---------- BOX HELPERS ----------

def box_area(b: BBox) -> int:
    x, y, w, h = b
    return w * h


def iou(b1: BBox, b2: BBox) -> float:
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2

    xa = max(x1, x2)
    ya = max(y1, y2)
    xb = min(x1 + w1, x2 + w2)
    yb = min(y1 + h1, y2 + h2)

    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0

    union = box_area(b1) + box_area(b2) - inter
    return inter / union


def containment_ratio(inner: BBox, outer: BBox) -> float:
    xi, yi, wi, hi = inner
    xo, yo, wo, ho = outer

    xa = max(xi, xo)
    ya = max(yi, yo)
    xb = min(xi + wi, xo + wo)
    yb = min(yi + hi, yo + ho)

    inter_w = max(0, xb - xa)
    inter_h = max(0, yb - ya)
    inter = inter_w * inter_h
    if inter == 0:
        return 0.0

    return inter / float(box_area(inner))


def cleanup_boxes(
    boxes: List[BBox],
    iou_thresh: float = 0.8,
    contain_thresh: float = 0.98,
) -> List[BBox]:
    if not boxes:
        return []

    boxes_sorted = sorted(boxes, key=box_area, reverse=True)
    kept: List[BBox] = []

    for b in boxes_sorted:
        drop = False
        for k in kept:
            if containment_ratio(b, k) >= contain_thresh:
                drop = True
                break
            if iou(b, k) >= iou_thresh:
                drop = True
                break
        if not drop:
            kept.append(b)

    kept.sort(key=lambda bb: (bb[1], bb[0]))
    return kept


# ---------- MORPHOLOGY + CONTOURS ----------

def find_text_boxes_morph(
    bw: np.ndarray,
    min_area_ratio: float = MIN_AREA_RATIO,
    min_height_ratio: float = MIN_HEIGHT_RATIO,
    horiz_kernel_width_ratio: float = HORIZ_KERNEL_WIDTH_RATIO,
) -> List[BBox]:
    """
    Morphology + contours text-region detector.
    Returns: list of (x, y, w, h) boxes.
    """
    h, w = bw.shape
    page_area = w * h

    inv = 255 - bw

    kernel_w = max(3, int(w * horiz_kernel_width_ratio))
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    morph = cv2.dilate(inv, horiz_kernel, iterations=1)

    contours, _ = cv2.findContours(
        morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes: List[BBox] = []
    min_area = min_area_ratio * page_area
    min_h = int(min_height_ratio * h)

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch

        if area < min_area:
            continue
        if ch < min_h:
            continue

        # filter “whole page” region
        if area > 0.8 * page_area:
            continue

        boxes.append((x, y, cw, ch))

    boxes = cleanup_boxes(boxes)
    return boxes


# ---------- VISUALIZATION ----------

def draw_boxes(
    img: np.ndarray,
    boxes: List[BBox],
    color=(0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out


# ---------- MAIN PIPELINE ----------

def main():
    img = load_image(str(INPUT_IMAGE_PATH))
    gray = preprocess_for_morph(img)
    bw = binarize(gray)

    boxes = find_text_boxes_morph(bw)

    print(f"Found {len(boxes)} text blocks")

    # --- prepare output dirs ---
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    page_name = Path(INPUT_IMAGE_PATH).stem
    page_dir = OUTPUT_BASE_DIR / page_name
    crops_dir = page_dir / "crops"
    page_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    # --- save debug visualization ---
    debug = draw_boxes(img, boxes)
    debug_path = page_dir / f"{page_name}_morph_debug.png"
    cv2.imwrite(str(debug_path), debug)
    print(f"Debug image: {debug_path}")

    # --- save JSON with all box coordinates ---
    regions = []
    for idx, (x, y, w, h) in enumerate(boxes):
        regions.append(
            {
                "id": idx,
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h),
                "type": "unknown",   # placeholder for later (Gemara/Rashi/Tosfos/etc)
            }
        )

        # also crop each ROI now
        crop = img[y:y + h, x:x + w]
        crop_path = crops_dir / f"roi_{idx:03d}.png"
        cv2.imwrite(str(crop_path), crop)

    layout = {
        "page_name": page_name,
        "image_path": str(INPUT_IMAGE_PATH),
        "regions": regions,
    }

    json_path = page_dir / f"{page_name}_layout.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)

    print(f"Layout JSON: {json_path}")
    print(f"Crops saved under: {crops_dir}")


if __name__ == "__main__":
    main()