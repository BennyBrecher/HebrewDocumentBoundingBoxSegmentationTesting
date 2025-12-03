import cv2
import numpy as np
from pathlib import Path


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


def preprocess_for_morph(img: np.ndarray) -> np.ndarray:
    """
    Basic preprocessing: grayscale + denoise (blur).
    Returns a grayscale image.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    return gray


def binarize(gray: np.ndarray) -> np.ndarray:
    """
    Convert grayscale to binary (black text on white).
    Uses adaptive thresholding for uneven lighting.
    Returns a binary image (0/255).
    """
    bw = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        15,
    )
    return bw


def find_text_boxes_morph(
    bw: np.ndarray,
    min_area_ratio: float = 0.0005,
    min_height_ratio: float = 0.01,
    horiz_kernel_width_ratio: float = 0.015,
) -> list[tuple[int, int, int, int]]:
    """
    Main M+C pipeline.

    bw: binary image with black text (0) on white (255)
    Returns: list of (x, y, w, h) bounding boxes.
    """
    h, w = bw.shape

    # Invert so text is white on black for morphology
    inv = 255 - bw

    # Horizontal-ish kernel to connect characters into lines/blocks
    kernel_width = max(3, int(w * horiz_kernel_width_ratio))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_width, 3))

    dilated = cv2.dilate(inv, kernel, iterations=1)

    # Find external contours (blobs of connected text)
    contours, _ = cv2.findContours(
        dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )

    boxes: list[tuple[int, int, int, int]] = []
    min_area = min_area_ratio * w * h
    min_h = int(min_height_ratio * h)

    for c in contours:
        x, y, cw, ch = cv2.boundingRect(c)
        area = cw * ch

        if area < min_area:
            continue
        if ch < min_h:
            continue

        boxes.append((x, y, cw, ch))

    # Optional: sort top-to-bottom, then left-to-right
    boxes.sort(key=lambda b: (b[1], b[0]))
    return boxes


def draw_boxes(
    img: np.ndarray,
    boxes: list[tuple[int, int, int, int]],
    color: tuple[int, int, int] = (0, 255, 0),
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
    gray = preprocess_for_morph(img)
    bw = binarize(gray)
    boxes = find_text_boxes_morph(bw)

    print(f"Found {len(boxes)} text blocks")
    for i, (x, y, w, h) in enumerate(boxes):
        print(f"{i}: x={x}, y={y}, w={w}, h={h}")

    debug = draw_boxes(img, boxes)
    out_path = str(Path(input_path).with_name("debug_morph_boxes.png"))
    cv2.imwrite(out_path, debug)
    print(f"Debug image saved to {out_path}")


if __name__ == "__main__":
    main()