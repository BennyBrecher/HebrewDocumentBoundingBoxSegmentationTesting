import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

BBox = Tuple[int, int, int, int]

INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches/Pictures/ProjectionBlocks/image/blocks/block_01.png"
)

# --------- helpers ----------

def load_image(path: str, max_dim: int = 2200):
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img

def make_kernel(kw: int, kh: int):
    kw = max(1, kw)
    kh = max(1, kh)
    return cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))

def find_blocks_from_mask(mask: np.ndarray, min_area_ratio: float = 0.01) -> list[BBox]:
    """Just to preview what boxes we'd get from the current morph mask."""
    h, w = mask.shape
    page_area = w * h
    min_area = min_area_ratio * page_area

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: list[BBox] = []

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch
        if area < min_area:
            continue
        if area > 0.95 * page_area:
            continue
        boxes.append((x, y, cw, ch))

    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes

def draw_boxes(img: np.ndarray, boxes: list[BBox]) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 0, 255), 3)
    return out

# --------- main GUI ----------

def main():
    img = load_image(INPUT_IMAGE_PATH)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape

    win = "Morphology Lab (SPACE=toggle boxes, b=save boxes img, s=save mask, q=quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1400, 800)

    # Trackbars:
    # threshold value (0-255); if 0 -> use Otsu
    cv2.createTrackbar("Thresh", win, 170, 255, lambda v: None)
    # kernel width/height in px
    cv2.createTrackbar("KernelW", win, 25, 200, lambda v: None)
    cv2.createTrackbar("KernelH", win, 15, 200, lambda v: None)
    # iterations
    cv2.createTrackbar("Iter", win, 1, 5, lambda v: None)
    # operation: 0=dilate, 1=erode, 2=open, 3=close
    cv2.createTrackbar("Op(0=Dil,1=Er,2=Op,3=Cl)", win, 3, 3, lambda v: None)

    show_boxes = False
    last_boxes: list[BBox] = []
    base_out_dir = Path(INPUT_IMAGE_PATH).parent

    while True:
        t = cv2.getTrackbarPos("Thresh", win)
        kw = cv2.getTrackbarPos("KernelW", win)
        kh = cv2.getTrackbarPos("KernelH", win)
        it = cv2.getTrackbarPos("Iter", win)
        op = cv2.getTrackbarPos("Op(0=Dil,1=Er,2=Op,3=Cl)", win)

        it = max(1, it)

        # --- threshold step: make binary w/ black background, white text ---
        if t == 0:
            # Otsu on demand
            _, bw_inv = cv2.threshold(
                gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
        else:
            _, bw_inv = cv2.threshold(gray, t, 255, cv2.THRESH_BINARY_INV)

        kernel = make_kernel(kw, kh)

        # --- morphology op ---
        if op == 0:       # dilate
            morph = cv2.dilate(bw_inv, kernel, iterations=it)
            op_name = "dilate"
        elif op == 1:     # erode
            morph = cv2.erode(bw_inv, kernel, iterations=it)
            op_name = "erode"
        elif op == 2:     # open
            morph = cv2.morphologyEx(bw_inv, cv2.MORPH_OPEN, kernel, iterations=it)
            op_name = "open"
        else:             # close
            morph = cv2.morphologyEx(bw_inv, cv2.MORPH_CLOSE, kernel, iterations=it)
            op_name = "close"

        # preview boxes only if toggled on
        if show_boxes:
            last_boxes = find_blocks_from_mask(morph, min_area_ratio=0.01)
            vis = draw_boxes(img, last_boxes)
        else:
            vis = img.copy()

        # make a side-by-side panel: original/threshold/morph
        bw_show = cv2.cvtColor(bw_inv, cv2.COLOR_GRAY2BGR)
        morph_show = cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)

        # resize all to same height for stacking
        def resize_to_height(im, h_target):
            h0, w0 = im.shape[:2]
            scale = h_target / h0
            return cv2.resize(im, (int(w0 * scale), h_target), interpolation=cv2.INTER_AREA)

        h_target = 700
        vis_r = resize_to_height(vis, h_target)
        bw_r = resize_to_height(bw_show, h_target)
        morph_r = resize_to_height(morph_show, h_target)

        panel = np.hstack([vis_r, bw_r, morph_r])

        txt = f"t={t or 'Otsu'}  op={op_name}  kw={kw} kh={kh} it={it}  boxes={len(last_boxes) if show_boxes else 0}"
        cv2.putText(
            panel, txt,
            (20, h_target - 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(win, panel)
        key = cv2.waitKey(50) & 0xFF

        if key == ord(" "):  # SPACE toggles box overlay calculation
            show_boxes = not show_boxes

        elif key == ord("b"):
            if last_boxes:
                boxed = draw_boxes(img, last_boxes)
                out_path = base_out_dir / "morph_blocks_preview.png"
                cv2.imwrite(str(out_path), boxed)
                print(f"Saved boxes preview to {out_path}")
            else:
                print("No boxes to save (toggle SPACE and tweak until you see them).")

        elif key == ord("s"):
            mask_path = base_out_dir / "morph_mask.png"
            cv2.imwrite(str(mask_path), morph)
            print(f"Saved current morph mask to {mask_path}")

        elif key in (27, ord("q")):
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()