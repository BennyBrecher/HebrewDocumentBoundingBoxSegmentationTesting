import cv2
import numpy as np
from pathlib import Path


# TODO: change this to where you put frozen_east_text_detection.pb

EAST_MODEL_PATH = (
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Models/frozen_east_text_detection.pb"
)

def load_image(path: str, max_dim: int = 2000) -> np.ndarray:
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


def decode_east(scores: np.ndarray,
                geometry: np.ndarray,
                score_thresh: float = 0.5):
    """
    Decode EAST output into bounding boxes and confidences (in feature-map coords).
    Returns:
        boxes: list of [x, y, w, h]
        confidences: list of float
    """
    # scores: (1, 1, Hf, Wf)
    # geometry: (1, 5, Hf, Wf)
    num_rows, num_cols = scores.shape[2], scores.shape[3]

    boxes = []
    confidences = []

    for y in range(num_rows):
        for x in range(num_cols):
            score = scores[0, 0, y, x]
            if score < score_thresh:
                continue

            # geometry channels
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

            # EAST computes the end point then subtracts w/h
            end_x = offset_x + (cos * d1) + (sin * d2)
            end_y = offset_y - (sin * d1) + (cos * d2)
            start_x = end_x - w
            start_y = end_y - h

            boxes.append([int(start_x), int(start_y), int(w), int(h)])
            confidences.append(float(score))

    return boxes, confidences


def find_text_boxes_east(
    img: np.ndarray,
    model_path: str = EAST_MODEL_PATH,
    score_thresh: float = 0.5,
    nms_thresh: float = 0.4,
    target_size: tuple[int, int] = (1280, 768),
) -> list[tuple[int, int, int, int]]:
    """
    Run EAST text detector on an image and return bounding boxes in original coords.
    Returns: list of (x, y, w, h)
    """
    H, W = img.shape[:2]
    newW, newH = target_size

    rW = W / float(newW)
    rH = H / float(newH)

    resized = cv2.resize(img, (newW, newH))

    # blob: NCHW, BGR -> RGB if swapRB=True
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

    # layer names for EAST
    layer_names = [
        "feature_fusion/Conv_7/Sigmoid",  # scores
        "feature_fusion/concat_3",        # geometry
    ]
    scores, geometry = net.forward(layer_names)

    boxes, confidences = decode_east(scores, geometry, score_thresh=score_thresh)

    # Non-maximum suppression to merge overlapping boxes
    indices = cv2.dnn.NMSBoxes(boxes, confidences, score_thresh, nms_thresh)

    final_boxes: list[tuple[int, int, int, int]] = []
    if len(indices) > 0:
        for i in indices.flatten():
            x, y, w_box, h_box = boxes[i]

            # Scale back to original image size
            x = int(x * rW)
            y = int(y * rH)
            w_box = int(w_box * rW)
            h_box = int(h_box * rH)

            # Clip to image bounds
            x = max(0, x)
            y = max(0, y)
            w_box = min(W - x, w_box)
            h_box = min(H - y, h_box)

            if w_box > 0 and h_box > 0:
                final_boxes.append((x, y, w_box, h_box))

    # Optional: sort boxes (top-to-bottom, then left-to-right)
    final_boxes.sort(key=lambda b: (b[1], b[0]))
    return final_boxes


def draw_boxes(
    img: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (0, 0, 255),
    thickness: int = 2,
) -> np.ndarray:
    """
    Draw rectangles on a copy of the image for debugging.
    """
    out = img.copy()
    for (x, y, w, h) in boxes:
        cv2.rectangle(out, (x, y), (x + w, y + h), color, thickness)
    return out


def main():
    # TODO: change this to an actual daf image path
    input_path = "/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches/Pictures/Pages/image.png"

    img = load_image(input_path)
    boxes = find_text_boxes_east(img)

    print(f"Found {len(boxes)} EAST text boxes")
    for i, (x, y, w, h) in enumerate(boxes):
        print(f"{i}: x={x}, y={y}, w={w}, h={h}")

    debug = draw_boxes(img, boxes)
    out_path = str(Path(input_path).with_name("debug_east_boxes.png"))
    cv2.imwrite(out_path, debug)
    print(f"Debug image saved to {out_path}")


if __name__ == "__main__":
    main()