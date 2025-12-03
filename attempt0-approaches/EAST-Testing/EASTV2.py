import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple

BBox = Tuple[int, int, int, int]

# ---------- PATHS (ADJUST IF NEEDED) ----------

EAST_MODEL_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Models/frozen_east_text_detection.pb"
)

INPUT_IMAGE_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/Pages/image.png"
)


# ---------- BASIC I/O ----------

def load_image(path: str, max_dim: int = 2000) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image: {path}")

    h, w = img.shape[:2]
    scale = min(max_dim / max(h, w), 1.0)
    if scale < 1.0:
        img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    return img


# ---------- EAST DECODE ----------

def decode_east(scores: np.ndarray,
                geometry: np.ndarray,
                score_thresh: float = 0.5):
    """
    Decode EAST output into bounding boxes and confidences (in feature-map coords).
    Returns:
        boxes: list of [x, y, w, h]
        confidences: list of float
    """
    num_rows, num_cols = scores.shape[2], scores.shape[3]

    boxes = []
    confidences = []

    for y in range(num_rows):
        for x in range(num_cols):
            score = scores[0, 0, y, x]
            if score < score_thresh:
                continue

            offset_x = x * 4.0
            offset_y = y * 4.0

            d0 = geometry[0, 0, y, x]  # top
            d1 = geometry[0, 1, y, x]  # right
            d2 = geometry[0, 2, y, x]  # bottom
            d3 = geometry[0, 3, y, x]  # left
            angle = geometry[0, 4, y, x]

            cos = np.cos(angle)
            sin = np.sin(angle)

            h = d0 + d2
            w = d1 + d3

            end_x = offset_x + (cos * d1) + (sin * d2)
            end_y = offset_y - (sin * d1) + (cos * d2)
            start_x = end_x - w
            start_y = end_y - h

            boxes.append([int(start_x), int(start_y), int(w), int(h)])
            confidences.append(float(score))

    return boxes, confidences


def run_east_raw(
    img: np.ndarray,
    model_path: str = EAST_MODEL_PATH,
    score_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    target_size: tuple[int, int] = (1280, 768),
) -> List[BBox]:
    """
    Run EAST text detector and return MANY small word/line boxes.
    """
    H, W = img.shape[:2]
    newW, newH = target_size

    rW = W / float(newW)
    rH = H / float(newH)

    resized = cv2.resize(img, (newW, newH))

    blob = cv2.dnn.blobFromImage(
        resized,
        scalefactor=1.0,
        size=(newW, newH),
        mean=(123.68, 116.78, 103.94),
        swapRB=True,
        crop=False,
    )

    net = cv2.dnn.readNet(model_path)
    net.setInput(blob)

    layer_names = [
        "feature_fusion/Conv_7/Sigmoid",  # scores
        "feature_fusion/concat_3",        # geometry
    ]
    scores, geometry = net.forward(layer_names)

    boxes, confidences = decode_east(scores, geometry, score_thresh=score_thresh)

    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_thresh, nms_thresh)

    final_boxes: List[BBox] = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w_box, h_box = boxes[i]

            x = int(x * rW)
            y = int(y * rH)
            w_box = int(w_box * rW)
            h_box = int(h_box * rH)

            x = max(0, x)
            y = max(0, y)
            w_box = max(1, min(W - x, w_box))
            h_box = max(1, min(H - y, h_box))

            final_boxes.append((x, y, w_box, h_box))

    return final_boxes


# ---------- MERGE RAW EAST BOXES INTO BLOCKS ----------

def merge_boxes_to_blocks(
    img_shape,
    boxes: List[BBox],
    kw_pixels: int,
    kh_pixels: int,
    min_block_area_ratio: float,
) -> List[BBox]:
    """
    Take raw EAST boxes, paint them on a mask, dilate to merge into larger blobs,
    then contour to get block-level boxes.
    """
    H, W = img_shape[:2]
    page_area = W * H
    min_block_area = min_block_area_ratio * page_area

    if not boxes:
        return []

    mask = np.zeros((H, W), dtype=np.uint8)
    for (x, y, w, h) in boxes:
        cv2.rectangle(mask, (x, y), (x + w, y + h), 255, -1)

    kw = max(3, kw_pixels)
    kh = max(3, kh_pixels)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kw, kh))
    merged = cv2.dilate(mask, kernel, iterations=1)

    contours, _ = cv2.findContours(
        merged, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    blocks: List[BBox] = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        area = w * h
        if area < min_block_area:
            continue
        blocks.append((x, y, w, h))

    blocks.sort(key=lambda b: (b[1], b[0]))
    return blocks


# ---------- VISUALIZATION ----------

def draw_boxes(
    img: np.ndarray,
    boxes: List[BBox],
    color=(0, 0, 255),
    thickness: int = 3,
) -> np.ndarray:
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out


# ---------- GUI LOOP ----------

def main():
    img = load_image(INPUT_IMAGE_PATH)
    H, W = img.shape[:2]

    print("Running EAST once to get raw boxes (this may take a few seconds)...")
    raw_boxes = run_east_raw(img)
    print(f"Raw EAST boxes: {len(raw_boxes)}")

    # OpenCV window + trackbars
    win_name = "EAST Block Tuner (press q or ESC to quit)"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1200, 800)

    # Kernel width/height in pixels (1..200)
    cv2.createTrackbar("KernelW(px)", win_name, 40, 200, lambda v: None)
    cv2.createTrackbar("KernelH(px)", win_name, 60, 200, lambda v: None)
    # Min block area ratio * 1000 (0..50 -> 0.000..0.050)
    cv2.createTrackbar("MinArea(x1000)", win_name, 3, 50, lambda v: None)

    while True:
        kw = cv2.getTrackbarPos("KernelW(px)", win_name)
        kh = cv2.getTrackbarPos("KernelH(px)", win_name)
        min_area_times_1000 = cv2.getTrackbarPos("MinArea(x1000)", win_name)

        if kw < 1:
            kw = 1
        if kh < 1:
            kh = 1

        min_area_ratio = max(0.0005, min_area_times_1000 / 1000.0)

        blocks = merge_boxes_to_blocks(
            img.shape,
            raw_boxes,
            kw_pixels=kw,
            kh_pixels=kh,
            min_block_area_ratio=min_area_ratio,
        )

        debug = draw_boxes(img, blocks, color=(0, 0, 255), thickness=3)

        # overlay text with current params
        txt = f"kw={kw}px  kh={kh}px  minArea={min_area_ratio:.4f}  blocks={len(blocks)}"
        cv2.putText(
            debug,
            txt,
            (20, H - 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            cv2.LINE_AA,
        )

        cv2.imshow(win_name, debug)
        key = cv2.waitKey(50) & 0xFF
        if key in (27, ord('q')):  # ESC or q
            break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()