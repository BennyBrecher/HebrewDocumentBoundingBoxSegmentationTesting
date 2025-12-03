import json
from pathlib import Path
from typing import List, Dict, Tuple

import cv2
import numpy as np
from PIL import Image

BBox = Tuple[int, int, int, int]

# ************ CONFIG – ADAPT PATHS IF NEEDED ************

BASE = Path("/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches")

LAYOUT_JSON_PATH = (
    BASE
    / "Pictures"
    / "LayoutFull"
    / "image"
    / "image_layout_full.json"
)

# *******************************************************


def load_layout(json_path: Path) -> Dict:
    with open(json_path, "r", encoding="utf-8") as f:
        return json.load(f)


def flatten_rois(layout: Dict) -> List[Dict]:
    """
    Flatten layout JSON into:
      {
        "element_id": "b0_r0",
        "block_id": 0,
        "roi_id": 0,
        "label": "rashi|gemara|tosfos|unknown",
        "x": ..., "y": ..., "w": ..., "h": ...,
        "roi_path": "...",  # optional
      }
    """
    flat: List[Dict] = []
    for block in layout["blocks"]:
        b_id = block["id"]
        for roi in block.get("rois", []):
            bp = roi["bbox_page"]  # [x, y, w, h]
            flat.append(
                {
                    "element_id": f"b{b_id}_r{roi['id']}",
                    "block_id": b_id,
                    "roi_id": roi["id"],
                    "label": roi.get("label", "unknown"),
                    "x": int(bp[0]),
                    "y": int(bp[1]),
                    "w": int(bp[2]),
                    "h": int(bp[3]),
                    "roi_path": roi.get("roi_path"),
                }
            )
    return flat


def label_color(label: str) -> Tuple[int, int, int]:
    """
    BGR colors per label for outer outlines.
    """
    label = (label or "").lower()
    if "rashi" in label:
        return (0, 0, 255)      # red
    if "gemara" in label:
        return (0, 255, 0)      # green
    if "tos" in label:         # tosfos / tosafot
        return (255, 0, 0)      # blue
    return (0, 255, 255)        # yellow for unknown


def main():
    layout = load_layout(LAYOUT_JSON_PATH)
    img_path = Path(layout["image_path"])

    # Load image
    pil_img = Image.open(img_path)
    orig_w, orig_h = pil_img.size
    base_bgr = cv2.imread(str(img_path))
    if base_bgr is None:
        raise RuntimeError(f"Could not read image: {img_path}")

    # Display scale so the page fits on screen
    max_display_w = 1300
    max_display_h = 800
    scale = min(
        1.0,
        max_display_w / float(orig_w),
        max_display_h / float(orig_h),
    )
    disp_w, disp_h = int(orig_w * scale), int(orig_h * scale)

    rois = flatten_rois(layout)

    main_win = "MarehMakom Layout Viewer"
    help_overlay_on = True

    # --- selection / windows state ---
    selected_ids = set()          # element_id strings
    roi_by_id = {r["element_id"]: r for r in rois}

    # Precompute scaled bboxes for hit-testing
    def scaled_bbox(r: Dict) -> BBox:
        return (
            int(r["x"] * scale),
            int(r["y"] * scale),
            int(r["w"] * scale),
            int(r["h"] * scale),
        )

    # --- detail windows management ---

    def open_or_update_roi_window(r: Dict):
        """
        Open (or refresh) a small window for this ROI.
        Window name is the element_id, so you can have multiple at once.
        """
        x, y, w, h = r["x"], r["y"], r["w"], r["h"]
        crop = base_bgr[y:y + h, x:x + w].copy()
        if crop.size == 0:
            return

        label = f"{r['label']} | block {r['block_id']} | roi {r['roi_id']}"
        cv2.rectangle(crop, (0, 0), (crop.shape[1], 30), (0, 0, 0), -1)
        cv2.putText(
            crop,
            label,
            (5, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # Placeholder text area (this is where Sefaria text will go later)
        cv2.putText(
            crop,
            "Temp text panel - hook to Sefaria later",
            (5, min(50, crop.shape[0] - 5)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 200, 200),
            1,
            cv2.LINE_AA,
        )

        win_name = r["element_id"]
        cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
        cv2.imshow(win_name, crop)

    def close_all_roi_windows():
        for rid in list(selected_ids):
            try:
                cv2.destroyWindow(rid)
            except cv2.error:
                pass
        selected_ids.clear()

    # --- mouse handling ---

    def on_mouse(event, x, y, flags, userdata):
        nonlocal selected_ids

        # Right click anywhere -> clear all
        if event == cv2.EVENT_RBUTTONDOWN:
            close_all_roi_windows()
            return

        if event != cv2.EVENT_LBUTTONDOWN:
            return

        # Screen coords -> original page coords
        page_x = int(x / scale)
        page_y = int(y / scale)

        hit_id = None
        for r in rois:
            rx, ry, rw, rh = r["x"], r["y"], r["w"], r["h"]
            if rx <= page_x < rx + rw and ry <= page_y < ry + rh:
                hit_id = r["element_id"]
                break

        if hit_id is None:
            return

        # Toggle selection
        if hit_id in selected_ids:
            # deselect & close window
            selected_ids.remove(hit_id)
            try:
                cv2.destroyWindow(hit_id)
            except cv2.error:
                pass
        else:
            selected_ids.add(hit_id)
            open_or_update_roi_window(roi_by_id[hit_id])

    cv2.namedWindow(main_win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(main_win, on_mouse)

    print("=== MarehMakom Layout Viewer ===")
    print("Mouse:")
    print("  - Left-click a highlighted region: toggle its ROI window on/off.")
    print("  - Right-click anywhere: close ALL ROI windows.")
    print("Keys:")
    print("  - h : toggle help overlay")
    print("  - c : clear selection + close all ROI windows")
    print("  - q or ESC : quit")

    while True:
        # draw page
        canvas = cv2.resize(
            base_bgr, (disp_w, disp_h), interpolation=cv2.INTER_AREA
        )

        # draw ROIs
        for r in rois:
            sx, sy, sw, sh = scaled_bbox(r)
            if sw <= 0 or sh <= 0:
                continue

            is_selected = r["element_id"] in selected_ids
            col = label_color(r["label"])

            if is_selected:
                # highlighted with cyan outline
                cv2.rectangle(
                    canvas,
                    (sx, sy),
                    (sx + sw, sy + sh),
                    (255, 255, 0),
                    3,
                )
            else:
                cv2.rectangle(
                    canvas,
                    (sx, sy),
                    (sx + sw, sy + sh),
                    col,
                    2,
                )

        # footer text
        footer = (
            f"ROIs: {len(rois)} | selected: {len(selected_ids)}  "
            "| L-click: toggle ROI  | R-click: clear  | h: help  | c: clear  | q/ESC: quit"
        )
        cv2.putText(
            canvas,
            footer,
            (10, disp_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (0, 0, 0),
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            footer,
            (10, disp_h - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

        # help overlay
        if help_overlay_on:
            lines = [
                "Controls:",
                "  - Left-click ROI: open/close ROI window",
                "  - Right-click: close ALL ROI windows",
                "  - c: clear selection",
                "  - h: toggle this help",
                "  - q or ESC: quit viewer",
            ]
            pad = 6
            x0, y0 = 10, 10
            text_w = 0
            text_h = 0
            for ln in lines:
                (tw, th), _ = cv2.getTextSize(
                    ln, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                )
                text_w = max(text_w, tw)
                text_h = th

            box_w = text_w + pad * 2
            box_h = text_h * len(lines) + pad * 2 + 5

            overlay = canvas.copy()
            cv2.rectangle(
                overlay,
                (x0, y0),
                (x0 + box_w, y0 + box_h),
                (0, 0, 0),
                -1,
            )
            alpha = 0.6
            canvas = cv2.addWeighted(
                overlay, alpha, canvas, 1 - alpha, 0
            )

            y = y0 + pad + text_h
            for ln in lines:
                cv2.putText(
                    canvas,
                    ln,
                    (x0 + pad, y),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                y += text_h

        cv2.imshow(main_win, canvas)

        key = cv2.waitKey(30) & 0xFF
        if key in (27, ord("q")):       # ESC or q
            break
        elif key == ord("h"):
            help_overlay_on = not help_overlay_on
        elif key == ord("c"):
            close_all_roi_windows()

    close_all_roi_windows()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()