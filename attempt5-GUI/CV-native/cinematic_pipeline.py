#Cinematic viewer for the finalized MarehMakom segmentation pipeline.
# Same core logic as full2.py, but instead of dumping a bunch of temp
# images, it shows a smooth animation of the main steps.
#
# Controls:
#   - SPACE : replay the cinematic
#   - Q / ESC : quit

import cv2
import json
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

BBox = Tuple[int, int, int, int]

# ---------- PATHS ----------

BASE_DIR = Path("/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches")

INPUT_IMAGE_PATH = (
    BASE_DIR
    / "Pictures"
    / "Pages"
    / "2a.png"
)

OUTPUT_BASE_DIR = (
    BASE_DIR
    / "Outputs"
    / "LayoutFull"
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

BIG_BLOCK_MIN_AREA_RATIO = 0.15    # only big blocks get inner segmentation

# ---------- INNER L-SHAPE PARAMS (block → Rashi / Gemara / Tosfos) ----------

INNER_THRESH = 246
INNER_KERNEL_W = 20
INNER_KERNEL_H = 21
INNER_ITER = 1

INNER_MIN_AREA_RATIO = 0.03    # relative to block area
MAX_INNER_COMPONENTS = 3

# ---------- CINEMATIC DISPLAY PARAMS ----------

DISPLAY_W = 1600
DISPLAY_H = 900
FADE_MS = 700          # crossfade duration between stages
HOLD_MS = 900          # how long each stage is held
ZOOM_STEPS = 40        # frames for zoom-in


# ---------- BASIC HELPERS ----------

def load_image(path: Path, max_dim: int = 2200) -> np.ndarray:
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return img


def to_color(img: np.ndarray) -> np.ndarray:
    """Ensure 3-channel BGR."""
    if img.ndim == 2:
        return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
    return img


def fit_to_canvas(img: np.ndarray) -> np.ndarray:
    """Letterbox the image into a fixed DISPLAY_W x DISPLAY_H canvas."""
    img = to_color(img)
    h, w = img.shape[:2]
    canvas = np.zeros((DISPLAY_H, DISPLAY_W, 3), dtype=np.uint8)
    canvas[:] = (18, 18, 18)

    scale = min(DISPLAY_W / w, DISPLAY_H / h)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)

    x0 = (DISPLAY_W - nw) // 2
    y0 = (DISPLAY_H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = resized
    return canvas


def add_caption(frame: np.ndarray, text: str) -> np.ndarray:
    """Add a sleek black caption bar at the top with white text."""
    frame = frame.copy()
    h, w = frame.shape[:2]

    bar_h = 40
    cv2.rectangle(frame, (0, 0), (w, bar_h), (0, 0, 0), -1)

    cv2.putText(
        frame,
        text,
        (18, int(bar_h * 0.7)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    return frame


def fade_between(win: str, a: np.ndarray, b: np.ndarray,
                 caption: str, duration_ms: int) -> bool:
    """Crossfade from frame a to frame b with caption."""
    a = fit_to_canvas(a)
    b = fit_to_canvas(b)
    steps = max(10, duration_ms // 30)
    for i in range(steps + 1):
        alpha = i / steps
        blended = cv2.addWeighted(a, 1 - alpha, b, alpha, 0)
        blended = add_caption(blended, caption)
        cv2.imshow(win, blended)
        if cv2.waitKey(duration_ms // steps) & 0xFF in (27, ord("q")):
            return False
    return True


def hold_frame(win: str, img: np.ndarray,
               caption: str, duration_ms: int) -> bool:
    """Show a single frame with caption for duration_ms."""
    frame = add_caption(fit_to_canvas(img), caption)
    elapsed = 0
    step = 30
    while elapsed < duration_ms:
        cv2.imshow(win, frame)
        key = cv2.waitKey(step) & 0xFF
        if key in (27, ord("q")):
            return False
        elapsed += step
    return True


def make_zoom_frames(base: np.ndarray, bbox: BBox,
                     steps: int = ZOOM_STEPS) -> List[np.ndarray]:
    """
    Create a list of frames that smoothly zoom from the full page
    into the given bbox.
    """
    base = to_color(base)
    H, W = base.shape[:2]
    x, y, w, h = bbox

    frames = []
    for i in range(steps):
        t = i / (steps - 1)

        # Interpolate crop corners
        x0 = int((1 - t) * 0 + t * x)
        y0 = int((1 - t) * 0 + t * y)
        x1 = int((1 - t) * W + t * (x + w))
        y1 = int((1 - t) * H + t * (y + h))

        x0 = max(0, min(x0, W - 1))
        y0 = max(0, min(y0, H - 1))
        x1 = max(x0 + 1, min(x1, W))
        y1 = max(y0 + 1, min(y1, H))

        crop = base[y0:y1, x0:x1]
        frames.append(crop)
    return frames


# ---------- SEGMENTATION HELPERS (same logic as full2.py) ----------

def binarize_inv_for_proj(gray: np.ndarray) -> np.ndarray:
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
    max_ink = float(ink_profile.max() or 1.0)
    thresh_val = rel_thresh * max_ink
    is_gap = ink_profile < thresh_val

    gaps: List[Tuple[int, int]] = []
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
    if in_gap:
        end = len(is_gap)
        if end - start >= min_len:
            gaps.append((start, end))
    return gaps


def _cuts_from_gaps(length: int, gaps: List[Tuple[int, int]]) -> List[int]:
    cuts = [0]
    for (s, e) in gaps:
        mid = (s + e) // 2
        cuts.append(mid)
    cuts.append(length)
    return sorted(set(cuts))


def projection_blocks(mask: np.ndarray) -> List[BBox]:
    h, w = mask.shape
    page_area = w * h

    col_ink = (mask > 0).sum(axis=0)
    v_gaps = _find_gaps_1d(col_ink, VERT_GAP_REL_INK, VERT_GAP_MIN_WIDTH_PX)
    v_cuts = _cuts_from_gaps(w, v_gaps)

    blocks: List[BBox] = []

    for vx0, vx1 in zip(v_cuts[:-1], v_cuts[1:]):
        strip = mask[:, vx0:vx1]
        if strip.size == 0:
            continue

        row_ink = (strip > 0).sum(axis=1)
        h_gaps = _find_gaps_1d(
            row_ink, HORIZ_GAP_REL_INK, HORIZ_GAP_MIN_HEIGHT_PX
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

    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks


def draw_boxes(img: np.ndarray, boxes: List[BBox]) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    return out


def make_inner_morph_mask(gray: np.ndarray) -> np.ndarray:
    _, bw_inv = cv2.threshold(gray, INNER_THRESH, 255, cv2.THRESH_BINARY_INV)
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT, (INNER_KERNEL_W, INNER_KERNEL_H)
    )
    mask = cv2.morphologyEx(bw_inv, cv2.MORPH_CLOSE, kernel, iterations=INNER_ITER)
    return mask


def extract_components(mask: np.ndarray) -> List[Dict]:
    h, w = mask.shape
    block_area = w * h

    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    comps: List[Dict] = []
    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < INNER_MIN_AREA_RATIO * block_area:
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

    if not comps:
        return []

    comps.sort(key=lambda d: d["area"], reverse=True)
    comps = comps[:MAX_INNER_COMPONENTS]
    comps.sort(key=lambda d: d["cx"])
    return comps


def guess_label(index: int, total: int) -> str:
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
    bx, by, bw, bh = bbox_block
    page_x0, page_y0 = page_offset

    comp_mask_full = np.zeros_like(base_mask, dtype=np.uint8)
    cv2.drawContours(comp_mask_full, [contour], -1, color=255, thickness=-1)

    crop_bgr = block_img_bgr[by:by + bh, bx:bx + bw]
    crop_mask = comp_mask_full[by:by + bh, bx:bx + bw]

    crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    crop_bgra[:, :, 3] = crop_mask

    out_name = f"block{block_idx:02d}_roi_{comp_idx:02d}_{label}.png"
    out_path = out_dir / out_name
    cv2.imwrite(str(out_path), crop_bgra)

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


def save_whole_block_as_roi(
    block_img_bgr: np.ndarray,
    block_bbox_page: BBox,
    block_idx: int,
    out_dir: Path,
) -> Dict:
    x, y, w, h = block_bbox_page
    crop_bgr = block_img_bgr.copy()
    crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    crop_bgra[:, :, 3] = 255

    out_name = f"block{block_idx:02d}_roi_00_block.png"
    out_path = out_dir / out_name
    cv2.imwrite(str(out_path), crop_bgra)

    return {
        "id": 0,
        "label": "block",
        "bbox_block": [0, 0, int(w), int(h)],
        "bbox_page": [int(x), int(y), int(w), int(h)],
        "roi_path": str(out_path),
    }


def draw_inner_components(block_img: np.ndarray, comps: List[Dict]) -> np.ndarray:
    out = block_img.copy()
    for c in comps:
        x, y, w, h = c["bbox"]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 2)
    return out


# ---------- MAIN PIPELINE + CINEMATIC ----------

def run_segmentation():
    """Run full2-style segmentation and also return intermediates for the cinematic."""
    OUTPUT_BASE_DIR.mkdir(parents=True, exist_ok=True)

    img = load_image(INPUT_IMAGE_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    page_area = W * H
    page_name = INPUT_IMAGE_PATH.stem

    # OUTER
    bw_inv = binarize_inv_for_proj(gray)
    proj_mask = morph_mask_proj(bw_inv)
    blocks = projection_blocks(proj_mask)

    print(f"Found {len(blocks)} projection blocks")

    block_overlay = draw_boxes(img, blocks)

    # Create final layout folders (same as full2.py)
    page_dir = OUTPUT_BASE_DIR / page_name
    blocks_dir = page_dir / "blocks"
    rois_dir = page_dir / "rois"
    page_dir.mkdir(parents=True, exist_ok=True)
    blocks_dir.mkdir(parents=True, exist_ok=True)
    rois_dir.mkdir(parents=True, exist_ok=True)

    debug_path = page_dir / f"{page_name}_projection_blocks.png"
    cv2.imwrite(str(debug_path), block_overlay)
    print(f"Saved block overlay: {debug_path}")

    layout_blocks = []

    # For cinematic: pick the biggest “big block” for zoom
    big_block_info = None  # (bbox_page, block_img, inner_mask, inner_overlay)

    for b_idx, (x, y, w, h) in enumerate(blocks):
        block_area = w * h
        area_ratio = block_area / float(page_area)

        block_img = img[y:y + h, x:x + w]
        block_gray = gray[y:y + h, x:x + w]

        block_crop_path = blocks_dir / f"block_{b_idx:02d}.png"
        cv2.imwrite(str(block_crop_path), block_img)

        rois_meta = []

        if area_ratio >= BIG_BLOCK_MIN_AREA_RATIO:
            inner_mask = make_inner_morph_mask(block_gray)
            comps = extract_components(inner_mask)
            print(f"Block {b_idx}: big block (area_ratio={area_ratio:.3f}), "
                  f"{len(comps)} inner components")

            inner_overlay = draw_inner_components(block_img, comps)

            # Keep the biggest big block for cinematic zoom
            if big_block_info is None or block_area > big_block_info[0][2] * big_block_info[0][3]:
                big_block_info = ((x, y, w, h), block_img, inner_mask, inner_overlay)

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

            if not rois_meta:
                rois_meta.append(
                    save_whole_block_as_roi(
                        block_img_bgr=block_img,
                        block_bbox_page=(x, y, w, h),
                        block_idx=b_idx,
                        out_dir=rois_dir,
                    )
                )
        else:
            print(f"Block {b_idx}: small block (area_ratio={area_ratio:.3f}), "
                  f"no inner segmentation")
            rois_meta.append(
                save_whole_block_as_roi(
                    block_img_bgr=block_img,
                    block_bbox_page=(x, y, w, h),
                    block_idx=b_idx,
                    out_dir=rois_dir,
                )
            )

        layout_blocks.append(
            {
                "id": b_idx,
                "bbox_page": [int(x), int(y), int(w), int(h)],
                "crop_path": str(block_crop_path),
                "rois": rois_meta,
            }
        )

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
    print(f"ROIs in:   {rois_dir}")

    return img, gray, bw_inv, proj_mask, block_overlay, big_block_info


def run_cinematic(img, gray, bw_inv, proj_mask, block_overlay, big_block_info):
    win = "MarehMakom Segmentation Cinematic"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, DISPLAY_W, DISPLAY_H)

    while True:
        # ----- main sequence -----
        if not hold_frame(win, img, "Original daf page", HOLD_MS):
            break
        if not fade_between(win, img, gray, "Converted to grayscale", FADE_MS):
            break
        if not hold_frame(win, gray, "Grayscale (brightness normalized)", HOLD_MS):
            break
        if not fade_between(win, gray, bw_inv,
                            "Binarized (white ink on black)", FADE_MS):
            break
        if not hold_frame(win, bw_inv,
                          "Thresholded page (ink vs background)", HOLD_MS):
            break
        if not fade_between(win, bw_inv, proj_mask,
                            "Morphology: closing small gaps", FADE_MS):
            break
        if not hold_frame(win, proj_mask,
                          "Morphology mask (joined text regions)", HOLD_MS):
            break
        if not fade_between(win, proj_mask, block_overlay,
                            "Projection blocks (whitespace-driven layout)", FADE_MS):
            break
        if not hold_frame(win, block_overlay,
                          "Final layout blocks overlaid on the daf", HOLD_MS):
            break

        # ----- zoom + inner segmentation if available -----
        if big_block_info is not None:
            bbox_page, big_block_img, inner_mask, inner_overlay = big_block_info

            # Zoom from full blocks overlay into main block
            zoom_frames = make_zoom_frames(block_overlay, bbox_page, ZOOM_STEPS)
            for z in zoom_frames:
                if not hold_frame(win, z, "Zooming into main sugya block", 40):
                    cv2.destroyWindow(win)
                    return

            # Show inner mask + overlay
            if not fade_between(win, big_block_img, inner_mask,
                                "Inner morphology inside big block", FADE_MS):
                break
            if not hold_frame(win, inner_mask,
                              "Connected components inside main block", HOLD_MS):
                break
            if not fade_between(win, inner_mask, inner_overlay,
                                "Final inner ROIs (Rashi / Gemara / Tosfos)", FADE_MS):
                break
            if not hold_frame(win, inner_overlay,
                              "Inner ROIs outlined inside main block", HOLD_MS):
                break

        # ----- end screen -----
        end_frame = fit_to_canvas(img)
        end_frame = add_caption(end_frame,
                                "Finished. SPACE = replay  |  Q / ESC = quit")
        cv2.imshow(win, end_frame)
        while True:
            key = cv2.waitKey(0) & 0xFF
            if key in (27, ord("q")):
                cv2.destroyWindow(win)
                return
            if key == 32:  # SPACE
                break

    cv2.destroyWindow(win)


def main():
    img, gray, bw_inv, proj_mask, block_overlay, big_block_info = run_segmentation()
    run_cinematic(img, gray, bw_inv, proj_mask, block_overlay, big_block_info)


if __name__ == "__main__":
    main()
