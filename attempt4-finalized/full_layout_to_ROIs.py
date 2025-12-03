import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

BBox = Tuple[int, int, int, int]

# ---------- PATHS ----------

INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/Pages/image.png"
)

OUTPUT_BASE_DIR = Path(
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/LayoutFull"
)

# ---------- OUTER PROJECTION PARAMS (page → big blocks) ----------

PROJ_THRESH_VALUE = 253        # from your lab
PROJ_KERNEL_SIZE = (9, 9)
PROJ_MORPH_ITER = 1

VERT_GAP_REL_INK = 0.10        # column is "gap" if ink < 10% of max
VERT_GAP_MIN_WIDTH_PX = 15

HORIZ_GAP_REL_INK = 0.15       # row is "gap" if ink < 15% of max
HORIZ_GAP_MIN_HEIGHT_PX = 15

MIN_BLOCK_AREA_RATIO = 0.01    # ignore blocks smaller than 1% of page
MIN_BLOCK_INK_RATIO = 0.05     # ignore mostly-white blocks

# ---------- INNER L-SHAPE PARAMS (block → Rashi / Gemara / Tosfos) ----------

INNER_THRESH = 246             # inner lab tuning
INNER_KERNEL_W = 20
INNER_KERNEL_H = 21
INNER_ITER = 1

INNER_MIN_AREA_RATIO = 0.01    # ignore tiny components (<1% of block area)


# ---------- BASIC HELPERS ----------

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


# ---------- OUTER: PROJECTION BLOCKS ----------

def binarize_inv_for_proj(gray: np.ndarray) -> np.ndarray:
    # black background, white text/ink
    if PROJ_THRESH_VALUE <= 0 or PROJ_THRESH_VALUE >= 255:
        _, bw_inv = cv2.threshold(
            gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
        )
    else:
        _, bw_inv = cv2.threshold(gray, PROJ_THRESH_VALUE, 255,
                                  cv2.THRESH_BINARY_INV)
    return bw_inv


def morph_mask_proj(bw_inv: np.ndarray) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, PROJ_KERNEL_SIZE)
    mask = cv2.morphologyEx(
        bw_inv, cv2.MORPH_CLOSE, kernel, iterations=PROJ_MORPH_ITER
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


# ---------- INNER: L-SHAPE COMPONENTS ----------

def make_inner_morph_mask(gray: np.ndarray) -> np.ndarray:
    """
    Returns a binary mask with white = ink region, black = background,
    using your tuned inner threshold + CLOSE kernel.
    """
    _, bw_inv = cv2.threshold(gray, INNER_THRESH, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (INNER_KERNEL_W, INNER_KERNEL_H)
    )
    mask = cv2.morphologyEx(bw_inv, cv2.MORPH_CLOSE, kernel, iterations=INNER_ITER)
    return mask


def extract_components(mask: np.ndarray) -> List[Dict]:
    """
    Find all big external components (white blobs) on the mask.
    Returns a list of dicts with contour + bbox + area + x_center.
    """
    h, w = mask.shape
    page_area = w * h

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    comps = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < INNER_MIN_AREA_RATIO * page_area:
            continue

        cx = x + cw / 2.0
        comps.append(
            {
                "contour": c,
                "bbox": (x, y, cw, ch),
                "area": area,
                "cx": cx,
            }
        )

    # left → right
    comps.sort(key=lambda d: d["cx"])
    return comps


def guess_label(index: int, total: int) -> str:
    """
    Dumb heuristic for now:
      left-most big region  -> 'rashi'
      middle big region     -> 'gemara'
      right-most big region -> 'tosfos'
    """
    if total == 1:
        return "unknown"
    if total == 2:
        return "left" if index == 0 else "right"
    if index == 0:
        return "rashi"
    elif index == total - 1:
        return "tosfos"
    else:
        return "gemara"


def save_component_roi(
    block_img_bgr: np.ndarray,
    base_mask: np.ndarray,
    contour,
    bbox_block: BBox,
    label: str,
    block_idx: int,
    comp_idx: int,
    out_dir: Path,
    page_offset: Tuple[int, int],
) -> Dict:
    """
    Build a per-component mask + BGRA crop and save as PNG.
    Also return its metadata for JSON.
    """
    bx, by, bw, bh = bbox_block
    page_x0, page_y0 = page_offset

    # per-component mask (block size)
    comp_mask_full = np.zeros_like(base_mask, dtype=np.uint8)
    cv2.drawContours(comp_mask_full, [contour], -1, color=255, thickness=-1)

    # crop image + mask to bbox
    crop_bgr = block_img_bgr[by:by + bh, bx:bx + bw]
    crop_mask = comp_mask_full[by:by + bh, bx:bx + bw]

    # BGR -> BGRA, alpha from mask
    crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    crop_bgra[:, :, 3] = crop_mask

    # name & path
    out_name = f"block{block_idx:02d}_roi_{comp_idx:02d}_{label}.png"
    out_path = out_dir / out_name
    cv2.imwrite(str(out_path), crop_bgra)

    # coordinates in page space
    page_bbox = (
        int(page_x0 + bx),
        int(page_y0 + by),
        int(bw),
        int(bh),
    )

    return {
        "id": comp_idx,
        "label": label,
        "bbox_block": [int(bx), int(by), int(bw), int(bh)],
        "bbox_page": list(page_bbox),
        "roi_path": str(out_path),
    }


# ---------- MAIN PIPELINE ----------

def main():
    img = load_image(INPUT_IMAGE_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    # OUTER: projection blocks
    bw_inv = binarize_inv_for_proj(gray)
    proj_mask = morph_mask_proj(bw_inv)
    blocks = projection_blocks(proj_mask)
    print(f"Found {len(blocks)} projection blocks")

    # prepare dirs
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)
    page_name = Path(INPUT_IMAGE_PATH).stem
    page_dir = OUTPUT_BASE_DIR / page_name
    blocks_dir = page_dir / "blocks"
    rois_dir = page_dir / "rois"
    page_dir.mkdir(parents=True, exist_ok=True)
    blocks_dir.mkdir(parents=True, exist_ok=True)
    rois_dir.mkdir(parents=True, exist_ok=True)

    # debug overlay for blocks
    debug = draw_boxes(img, blocks)
    debug_path = page_dir / f"{page_name}_projection_blocks.png"
    cv2.imwrite(str(debug_path), debug)
    print(f"Saved block overlay: {debug_path}")

    layout_blocks = []

    # For each outer block: save crop + run inner L-shape segmentation
    for b_idx, (x, y, w, h) in enumerate(blocks):
        block_img = img[y:y + h, x:x + w]
        block_gray = gray[y:y + h, x:x + w]

        # save block crop (rectangular)
        block_crop_path = blocks_dir / f"block_{b_idx:02d}.png"
        cv2.imwrite(str(block_crop_path), block_img)

        # inner segmentation on this block
        inner_mask = make_inner_morph_mask(block_gray)
        comps = extract_components(inner_mask)
        print(f"Block {b_idx}: found {len(comps)} inner components")

        rois_meta = []
        for c_idx, comp in enumerate(comps):
            label = guess_label(c_idx, len(comps))
            roi_meta = save_component_roi(
                block_img_bgr=block_img,
                base_mask=inner_mask,
                contour=comp["contour"],
                bbox_block=comp["bbox"],
                label=label,
                block_idx=b_idx,
                comp_idx=c_idx,
                out_dir=rois_dir,
                page_offset=(x, y),
            )
            rois_meta.append(roi_meta)

        layout_blocks.append(
            {
                "id": b_idx,
                "bbox_page": [int(x), int(y), int(w), int(h)],
                "crop_path": str(block_crop_path),
                "rois": rois_meta,
            }
        )

    # write layout JSON
    layout = {
        "page_name": page_name,
        "image_path": str(INPUT_IMAGE_PATH),
        "blocks": layout_blocks,
    }

    json_path = page_dir / f"{page_name}_layout_full.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(layout, f, ensure_ascii=False, indent=2)

    print(f"Saved full layout JSON: {json_path}")
    print(f"Blocks in: {blocks_dir}")
    print(f"ROIs in:    {rois_dir}")


if __name__ == "__main__":
    main()