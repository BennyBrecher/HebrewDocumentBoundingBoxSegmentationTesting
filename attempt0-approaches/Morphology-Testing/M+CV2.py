import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

BBox = Tuple[int, int, int, int]  # (x, y, w, h)


# ---------- I/O & PREPROCESSING ----------

def load_image(path: str, max_dim: int = 2200) -> np.ndarray:
    """
    Load an image from disk and optionally downscale
    so the longest side is at most max_dim pixels.
    """
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


def preprocess_for_morph(img: np.ndarray) -> np.ndarray:
    """
    Basic preprocessing: grayscale + denoise (blur).
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def binarize(gray: np.ndarray) -> np.ndarray:
    """
    Binary image: black text on white background.
    Adaptive threshold works well on scans.
    """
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
    """
    How much of `inner` lies inside `outer` (0..1).
    """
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
    """
    Remove only *near duplicate* or almost fully contained boxes.
    Keep distinct regions.
    """
    if not boxes:
        return []

    # largest first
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
    min_area_ratio: float = 0.0002,
    min_height_ratio: float = 0.007,
    horiz_kernel_width_ratio: float = 0.01,
) -> List[BBox]:
    """
    Morphology + contours text-region detector.
    Returns: list of (x, y, w, h) boxes.
    """
    h, w = bw.shape
    page_area = w * h

    # Invert: white text on black for dilation
    inv = 255 - bw

    # Light horizontal dilation to join letters into short lines/blocks
    kernel_w = max(3, int(w * horiz_kernel_width_ratio))  # small, so we don't fuse whole page
    horiz_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_w, 3))
    morph = cv2.dilate(inv, horiz_kernel, iterations=1)

    # Find contours
    contours, _ = cv2.findContours(
        morph, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes: List[BBox] = []
    min_area = min_area_ratio * page_area
    min_h = int(min_height_ratio * h)

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch

        # Ignore tiny blobs
        if area < min_area:
            continue
        if ch < min_h:
            continue

        # Ignore page-border-sized boxes (like the one you just saw)
        if area > 0.8 * page_area:
            continue

        boxes.append((x, y, cw, ch))

    boxes = cleanup_boxes(boxes)
    return boxes


# ---------- VISUALIZATION ----------

def draw_boxes(
    img: np.ndarray,
    boxes: List[BBox],
    color: Tuple[int, int, int] = (0, 255, 0),
    thickness: int = 2,
) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out


# ---------- MAIN ----------

def main():
    # your daf image path
    input_path = (
        "/Users/bennybrecher/PythonProjects/"
        "TestingBoundingBoxApproaches/Pictures/Pages/image.png"
    )

    img = load_image(input_path)
    gray = preprocess_for_morph(img)
    bw = binarize(gray)
    boxes = find_text_boxes_morph(bw)

    print(f"Found {len(boxes)} text blocks")
    for i, (x, y, w, h) in enumerate(boxes):
        print(f"{i}: x={x}, y={y}, w={w}, h={h}")

    debug = draw_boxes(img, boxes)
    out_path = str(Path(input_path).with_name("debug_morph_boxes_v2.png"))
    cv2.imwrite(out_path, debug)
    print(f"Debug image saved to {out_path}")


if __name__ == "__main__":
    main()