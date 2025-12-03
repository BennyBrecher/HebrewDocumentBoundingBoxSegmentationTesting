import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple

BBox = Tuple[int, int, int, int]

# ---------- PATHS ----------

INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/Pages/image.png"
)

OUTPUT_BASE_DIR = Path(
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/ProjectionBlocks"
)

# ---------- PARAMS (tweak these) ----------

THRESH_VALUE = 253           # from your lab screenshot
KERNEL_SIZE = (9, 9)         # smaller than lab; just enough to thicken text
MORPH_ITERATIONS = 1

VERT_GAP_REL_INK = 0.10      # column is "gap" if ink < 10% of max column ink
VERT_GAP_MIN_WIDTH_PX = 15   # ignore skinny gaps

HORIZ_GAP_REL_INK = 0.15     # row is "gap" if ink < 15% of max row ink
HORIZ_GAP_MIN_HEIGHT_PX = 15

MIN_BLOCK_AREA_RATIO = 0.01  # ignore blocks smaller than 1% of page
MIN_BLOCK_INK_RATIO = 0.05   # ignore blocks that are mostly white


# ---------- HELPERS ----------

def load_image(path: str, max_dim: int = 2200) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return img


def binarize_inv(gray: np.ndarray) -> np.ndarray:
    # black background, white text/ink
    if THRESH_VALUE <= 0 or THRESH_VALUE >= 255:
        _, bw_inv = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, bw_inv = cv2.threshold(gray, THRESH_VALUE, 255,
                                  cv2.THRESH_BINARY_INV)
    return bw_inv


def morph_mask(bw_inv: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, KERNEL_SIZE)
    mask = cv2.morphologyEx(
        bw_inv, cv2.MORPH_CLOSE, kernel, iterations=MORPH_ITERATIONS
    )
    return mask


def _find_gaps_1d(ink_profile: np.ndarray,
                  rel_thresh: float,
                  min_len: int) -> List[Tuple[int, int]]:
    """
    ink_profile: 1D array (per-col or per-row ink counts)
    rel_thresh:  fraction of max ink below which it's "gap"
    Returns list of [start, end) index ranges that are gaps.
    """
    max_ink = float(ink_profile.max() or 1.0)
    thresh_val = rel_thresh * max_ink

    is_gap = ink_profile < thresh_val

    gaps = []
    in_gap = False
    start = 0
    for i, g in enumerate(is_gap):
        if g and not in_gap:
            in_gap = True
            start = i
        elif not g and in_gap:
            end = i
            if end - start >= min_len:
                gaps.append((start, end))
            in_gap = False
    # tail
    if in_gap:
        end = len(is_gap)
        if end - start >= min_len:
            gaps.append((start, end))

    return gaps


def _cuts_from_gaps(length: int, gaps: List[Tuple[int, int]]) -> List[int]:
    """
    Convert gaps into cut positions. We cut at midpoints of gaps.
    Always include 0 and length at ends.
    """
    cuts = [0]
    for (s, e) in gaps:
        mid = (s + e) // 2
        cuts.append(mid)
    cuts.append(length)
    cuts = sorted(set(cuts))
    return cuts


def projection_blocks(mask: np.ndarray) -> List[BBox]:
    """
    Use vertical + horizontal projections on the binary mask to produce
    rectangular blocks between whitespace gutters.
    """
    h, w = mask.shape
    page_area = w * h

    # --- vertical gaps ---
    col_ink = (mask > 0).sum(axis=0)  # per column
    v_gaps = _find_gaps_1d(
        col_ink,
        rel_thresh=VERT_GAP_REL_INK,
        min_len=VERT_GAP_MIN_WIDTH_PX,
    )
    v_cuts = _cuts_from_gaps(w, v_gaps)

    blocks: List[BBox] = []

    # for each vertical strip, find horizontal gaps
    for vx0, vx1 in zip(v_cuts[:-1], v_cuts[1:]):
        strip = mask[:, vx0:vx1]
        if strip.size == 0:
            continue

        row_ink = (strip > 0).sum(axis=1)
        h_gaps = _find_gaps_1d(
            row_ink,
            rel_thresh=HORIZ_GAP_REL_INK,
            min_len=HORIZ_GAP_MIN_HEIGHT_PX,
        )
        h_cuts = _cuts_from_gaps(h, h_gaps)

        for vy0, vy1 in zip(h_cuts[:-1], h_cuts[1:]):
            sub = mask[vy0:vy1, vx0:vx1]
            if sub.size == 0:
                continue

            area = (vx1 - vx0) * (vy1 - vy0)
            if area < MIN_BLOCK_AREA_RATIO * page_area:
                continue

            ink_ratio = float((sub > 0).sum()) / float(area)
            if ink_ratio < MIN_BLOCK_INK_RATIO:
                continue

            blocks.append((vx0, vy0, vx1 - vx0, vy1 - vy0))

    # sort nicely
    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks


def draw_boxes(img: np.ndarray, boxes: List[BBox]) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    return out


# ---------- MAIN ----------

def main():
    img = load_image(INPUT_IMAGE_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    bw_inv = binarize_inv(gray)
    mask = morph_mask(bw_inv)

    blocks = projection_blocks(mask)
    print(f"Found {len(blocks)} projection blocks")

    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    page_name = Path(INPUT_IMAGE_PATH).stem
    page_dir = OUTPUT_BASE_DIR / page_name
    crops_dir = page_dir / "blocks"
    page_dir.mkdir(parents=True, exist_ok=True)
    crops_dir.mkdir(parents=True, exist_ok=True)

    # save visualizations
    debug = draw_boxes(img, blocks)
    debug_path = page_dir / f"{page_name}_projection_blocks.png"
    cv2.imwrite(str(debug_path), debug)
    print(f"Saved debug overlay: {debug_path}")

    # save crops + JSON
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
                "crop_path": str(crop_path),
                "type": "unknown",
            }
        )

    layout = {
        "page_name": page_name,
        "image_path": str(INPUT_IMAGE_PATH),
        "blocks": regions,
    }

    json_path = page_dir / f"{page_name}_projection_blocks.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)

    print(f"Saved layout JSON: {json_path}")
    print(f"Crops in: {crops_dir}")


if __name__ == "__main__":
    main()