import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict

# === paths ===
INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches/Pictures/ProjectionBlocks/image/blocks/block_01.png"
)

OUT_DIR = Path(
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/LshapeROI_multi"
)

# === use the SAME params you liked in the lab ===
THRESH = 246        # or 253 – whatever your lab file is using now
KERNEL_W = 20
KERNEL_H = 21
ITER = 1

MIN_AREA_RATIO = 0.01   # ignore tiny specks (<1% of page area)


def load_image(path: str, max_dim: int = 2200):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA)
    return img


def make_morph_mask(gray: np.ndarray) -> np.ndarray:
    """
    Returns a binary mask with white = ink region, black = background,
    using your tuned threshold + CLOSE kernel.
    """
    # 1) binary inverse (white where text is)
    _, bw_inv = cv2.threshold(gray, THRESH, 255, cv2.THRESH_BINARY_INV)

    # 2) morphology CLOSE to thicken / join regions
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (KERNEL_W, KERNEL_H))
    mask = cv2.morphologyEx(bw_inv, cv2.MORPH_CLOSE, kernel, iterations=ITER)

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
        if area < MIN_AREA_RATIO * page_area:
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
    Very dumb heuristic:
      left-most big region  -> 'rashi'
      middle big region     -> 'gemara'
      right-most big region -> 'tosfos'
    Adjust later if you have more than 3.
    """
    if total == 1:
        return "unknown"

    if total == 2:
        return "left" if index == 0 else "right"

    # total >= 3 – assume 3 main ones
    if index == 0:
        return "rashi"
    elif index == total - 1:
        return "tosfos"
    else:
        return "gemara"


def save_component_roi(img_bgr: np.ndarray,
                       base_mask: np.ndarray,
                       contour,
                       bbox,
                       label: str,
                       idx: int):
    """
    Build a per-component mask + BGRA crop and save as PNG.
    """
    x, y, w, h = bbox

    # per-component mask (full page size)
    comp_mask_full = np.zeros_like(base_mask, dtype=np.uint8)
    cv2.drawContours(comp_mask_full, [contour], -1, color=255, thickness=-1)

    # crop image + mask to bbox
    crop_bgr = img_bgr[y:y + h, x:x + w]
    crop_mask = comp_mask_full[y:y + h, x:x + w]

    # BGR -> BGRA
    crop_bgra = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2BGRA)
    crop_bgra[:, :, 3] = crop_mask  # alpha channel

    out_name = f"roi_{idx:02d}_{label}.png"
    out_path = OUT_DIR / out_name
    cv2.imwrite(str(out_path), crop_bgra)
    print(f"Saved {label} ROI -> {out_path}")


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    img = load_image(INPUT_IMAGE_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mask = make_morph_mask(gray)
    comps = extract_components(mask)

    print(f"Found {len(comps)} big components")

    for idx, comp in enumerate(comps):
        label = guess_label(idx, len(comps))
        save_component_roi(
            img_bgr=img,
            base_mask=mask,
            contour=comp["contour"],
            bbox=comp["bbox"],
            label=label,
            idx=idx,
        )


if __name__ == "__main__":
    main()