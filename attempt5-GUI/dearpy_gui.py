"""
MarehMakom Layout Viewer (DearPyGUI version)

- Shows full daf image on the LEFT with ROI outlines
- Shows selected ROIs in a sidebar on the RIGHT
- Clicking an ROI toggles its card in the sidebar
- Multiple ROIs can be open at once
- Sidebar cards contain placeholder text (future: Sefaria)

Requirements (inside your venv):
    pip install dearpygui opencv-python numpy
"""

import json
from dataclasses import dataclass
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import cv2
import numpy as np
import dearpygui.dearpygui as dpg

# --------------------------------------------------------------------
# CONFIG – CHANGE THIS PATH TO YOUR REAL LAYOUT JSON
# --------------------------------------------------------------------

LAYOUT_JSON_PATH = Path(
    "/Users/bennybrecher/PythonProjects/"
    "TestingBoundingBoxApproaches/Pictures/LayoutFull/image/image_layout_full.json"
)


# --------------------------------------------------------------------
# DATA STRUCTURES
# --------------------------------------------------------------------

@dataclass
class ROI:
    id: str
    block_id: int
    label: str
    x: int
    y: int
    w: int
    h: int
    crop_path: Optional[str] = None  # optional thumbnail image

    # filled later:
    norm: Tuple[float, float, float, float] = (0, 0, 0, 0)  # (xn, yn, wn, hn)


@dataclass
class Layout:
    page_image: Path
    rois: List[ROI]
    page_w: int
    page_h: int


# --------------------------------------------------------------------
# LAYOUT LOADING (ADAPT THIS TO MATCH YOUR JSON IF NEEDED)
# --------------------------------------------------------------------

def load_layout(json_path: Path) -> Layout:
    """
    Reads the layout JSON and page image.

    Expected structure:
    {
      "page_image": "/abs/path/to/page.png",
      "rois": [
        { "id": "...", "block_id": 0, "x": .., "y": .., "w": .., "h": ..,
          "label": "rashi/gemara/tosfos/unknown", "crop_path": "/abs/path/to/crop.png" }
      ]
    }

    If your JSON is different, adapt this function.
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    page_path = (
        data.get("page_image")
        or data.get("image_path")
        or data.get("image")
        or data.get("page")
    )
    if not page_path:
        raise ValueError(
            "Could not find 'page_image' (or similar) in layout JSON. "
            "Please adapt load_layout()."
        )

    page_path = Path(page_path)
    if not page_path.is_absolute():
        page_path = (json_path.parent / page_path).resolve()

    img_bgr = cv2.imread(str(page_path))
    if img_bgr is None:
        raise ValueError(f"Could not read page image: {page_path}")
    ph, pw = img_bgr.shape[:2]

    rois: List[ROI] = []
    raw_rois = data.get("rois") or data.get("blocks") or []

    for idx, r in enumerate(raw_rois):
        rid = str(r.get("id", idx))
        bx = int(r.get("x", 0))
        by = int(r.get("y", 0))
        bw = int(r.get("w", 0))
        bh = int(r.get("h", 0))
        label = str(r.get("label", "unknown"))
        block_id = int(r.get("block_id", r.get("block", 0)))
        crop_path = r.get("crop_path")

        if crop_path:
            crop_path = str(
                (json_path.parent / crop_path).resolve()
                if not Path(crop_path).is_absolute()
                else Path(crop_path)
            )

        rois.append(
            ROI(
                id=rid,
                block_id=block_id,
                label=label,
                x=bx,
                y=by,
                w=bw,
                h=bh,
                crop_path=crop_path,
            )
        )

    # Fill normalized coords
    for r in rois:
        xn = r.x / pw
        yn = r.y / ph
        wn = r.w / pw
        hn = r.h / ph
        r.norm = (xn, yn, wn, hn)

    return Layout(page_image=page_path, rois=rois, page_w=pw, page_h=ph)


# --------------------------------------------------------------------
# IMAGE -> DPG TEXTURE HELPER
# --------------------------------------------------------------------

def load_image_texture(path: Path) -> Tuple[int, int, int]:
    """
    Load an image with cv2 and register a DearPyGUI RGBA texture.

    Returns: (texture_id, width, height)
    """
    img_bgr = cv2.imread(str(path))
    if img_bgr is None:
        raise ValueError(f"Could not read image: {path}")

    # BGR -> RGBA (adds alpha=255 automatically)
    img_rgba = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGBA)
    h, w = img_rgba.shape[:2]

    # normalize to [0,1] float32 for DPG, 4 channels
    img_float = (img_rgba.astype(np.float32) / 255.0).flatten()

    with dpg.texture_registry():
        tex_id = dpg.add_static_texture(width=w, height=h, default_value=img_float)

    return tex_id, w, h


# --------------------------------------------------------------------
# COLOR + LABEL HELPERS
# --------------------------------------------------------------------

def label_color(label: str) -> Tuple[int, int, int, int]:
    """
    Map ROI label to RGBA color.
    """
    label_lower = label.lower()
    if "rashi" in label_lower:
        return (255, 200, 0, 255)  # gold
    if "gemara" in label_lower:
        return (0, 220, 120, 255)  # greenish
    if "tos" in label_lower or "tosfos" in label_lower or "tosafot" in label_lower:
        return (0, 160, 255, 255)  # blue
    if "block" in label_lower:
        return (255, 255, 255, 255)  # white border
    return (255, 80, 80, 255)  # red default


# --------------------------------------------------------------------
# GLOBAL STATE
# --------------------------------------------------------------------

class ViewerState:
    def __init__(self, layout: Layout):
        self.layout = layout
        self.page_tex_id: int = 0
        self.page_tex_w: int = layout.page_w
        self.page_tex_h: int = layout.page_h

        self.main_window_id: int = 0
        self.canvas_window_id: int = 0
        self.canvas_drawlist_id: int = 0
        self.sidebar_window_id: int = 0

        # scale + offset: maps page coords -> screen
        self.scale: float = 1.0
        self.canvas_origin: Tuple[int, int] = (0, 0)

        # ROI handles
        self.rois: List[ROI] = layout.rois
        self.roi_rect_ids: Dict[str, int] = {}  # roi.id -> draw_rect_id

        # selected -> sidebar items
        self.selected_ids: List[str] = []
        self.sidebar_cards: Dict[str, int] = {}  # roi.id -> dpg item

        self.help_visible: bool = True


# --------------------------------------------------------------------
# GUI BUILD
# --------------------------------------------------------------------

def build_gui(state: ViewerState):
    dpg.create_context()

    # Load page image as texture
    tex_id, tw, th = load_image_texture(state.layout.page_image)
    state.page_tex_id = tex_id
    state.page_tex_w = tw
    state.page_tex_h = th

    # Basic viewport
    viewport_w, viewport_h = 1400, 900
    dpg.create_viewport(
        title="MarehMakom Layout Viewer",
        width=viewport_w,
        height=viewport_h,
        resizable=True,
    )
    dpg.setup_dearpygui()

    # Main window
    with dpg.window(label="MarehMakom Layout Viewer",
                    tag="primary_window",
                    no_collapse=True):
        state.main_window_id = dpg.last_item()

        # horizontal split: left = canvas, right = sidebar
        canvas_width = int(viewport_w * 0.70)
        sidebar_width = int(viewport_w * 0.30)

        with dpg.group(horizontal=True):
            with dpg.child_window(
                width=canvas_width, autosize_y=True, tag="canvas_window"
            ):
                state.canvas_window_id = dpg.last_item()
                # Drawlist for page image + rectangles
                state.canvas_drawlist_id = dpg.add_drawlist(
                    width=-1, height=-1, tag="canvas_drawlist"
                )

            with dpg.child_window(
                width=sidebar_width, autosize_y=True, tag="sidebar_window"
            ):
                state.sidebar_window_id = dpg.last_item()
                dpg.add_text("Selected ROIs")
                dpg.add_separator()
                dpg.add_text("(Click regions on the page to open cards here.)")
                dpg.add_spacer(height=5)
                dpg.add_separator()
                dpg.add_spacer(height=5)

                # placeholder container; each ROI card will be added under this
                dpg.add_child_window(
                    autosize_x=True,
                    autosize_y=True,
                    tag="sidebar_content",
                    border=False,
                )

        # status bar at the bottom
        dpg.add_separator()
        dpg.add_text(
            f"ROIs: {len(state.rois)}  |  L-click = toggle ROI  |  "
            f"R-click = clear selection  |  h = help  |  q / ESC = quit",
            tag="status_bar_text",
        )

    dpg.set_primary_window("primary_window", True)

    # Draw after first frame when geometry exists
    dpg.set_frame_callback(1, lambda: redraw_canvas(state))

    # Global handlers: mouse + keys
    with dpg.handler_registry():
        # mouse clicks
        dpg.add_mouse_click_handler(
            callback=lambda s, a, u: on_canvas_click(state, s, a, u)
        )

        # keys
        dpg.add_key_press_handler(
            key=dpg.mvKey_H,
            callback=lambda s, a, u: toggle_help_overlay(state),
        )
        dpg.add_key_press_handler(
            key=dpg.mvKey_C,
            callback=lambda s, a, u: clear_selection(state),
        )
        dpg.add_key_press_handler(
            key=dpg.mvKey_Q,
            callback=lambda s, a, u: dpg.stop_dearpygui(),
        )
        dpg.add_key_press_handler(
            key=dpg.mvKey_Escape,
            callback=lambda s, a, u: dpg.stop_dearpygui(),
        )

    # Resize callback – recompute canvas layout & redraw
    def on_viewport_resize(sender, app_data):
        redraw_canvas(state)

    dpg.set_viewport_resize_callback(on_viewport_resize)

    # Start
    dpg.show_viewport()
    dpg.maximize_viewport()  # will use full screen, page left, sidebar right
    dpg.start_dearpygui()
    dpg.destroy_context()


# --------------------------------------------------------------------
# CANVAS + ROI DRAWING
# --------------------------------------------------------------------

def compute_canvas_geometry(state: ViewerState) -> None:
    """
    Compute how to fit the page image inside the canvas window.
    IMPORTANT: use LOCAL coordinates (0,0) because we're drawing
    inside a drawlist that lives in the child window.
    """
    # size of the canvas window in its own coordinates
    size = dpg.get_item_rect_size(state.canvas_window_id)
    cw_w = max(1, int(size[0]))
    cw_h = max(1, int(size[1]))

    page_w = state.page_tex_w
    page_h = state.page_tex_h

    # fit height first
    scale = cw_h / page_h
    if page_w * scale > cw_w:
        scale = cw_w / page_w

    img_draw_w = int(page_w * scale)
    img_draw_h = int(page_h * scale)

    # center horizontally (and vertically, why not) INSIDE the canvas
    offset_x = (cw_w - img_draw_w) // 2
    offset_y = (cw_h - img_draw_h) // 2

    state.scale = scale
    # origin is now local to the drawlist (0,0 = top-left of canvas window)
    state.canvas_origin = (offset_x, offset_y)


def redraw_canvas(state: ViewerState):
    """
    Redraw the page image and all ROI rectangles.
    """
    if not dpg.does_item_exist(state.canvas_drawlist_id):
        return

    dpg.delete_item(state.canvas_drawlist_id, children_only=True)

    compute_canvas_geometry(state)

    ox, oy = state.canvas_origin
    scale = state.scale
    page_w = state.page_tex_w
    page_h = state.page_tex_h

    # Draw page image
    dpg.draw_image(
        state.page_tex_id,
        (ox, oy),
        (ox + page_w * scale, oy + page_h * scale),
        parent=state.canvas_drawlist_id,
    )

    # Draw ROI rectangles
    state.roi_rect_ids.clear()

    for roi in state.rois:
        xn, yn, wn, hn = roi.norm
        sx = ox + xn * page_w * scale
        sy = oy + yn * page_h * scale
        ex = sx + wn * page_w * scale
        ey = sy + hn * page_h * scale

        color = label_color(roi.label)
        thickness = 3
        if roi.id in state.selected_ids:
            thickness = 5  # slightly thicker if selected

        rect_id = dpg.draw_rectangle(
            (sx, sy),
            (ex, ey),
            color=color,
            thickness=thickness,
            parent=state.canvas_drawlist_id,
        )
        state.roi_rect_ids[roi.id] = rect_id

    # Optional help overlay
    if state.help_visible:
        draw_help_overlay(state)


def draw_help_overlay(state: ViewerState):
    ox, oy = state.canvas_origin
    x0 = ox + 15
    y0 = oy + 15

    lines = [
        "Controls:",
        "  - Left-click ROI: toggle ROI panel card",
        "  - Right-click anywhere on page: clear selection",
        "  - h: toggle this help",
        "  - c: clear & close all ROI cards",
        "  - q / ESC: quit viewer",
    ]

    line_height = 18
    max_w = 0
    for t in lines:
        w = dpg.get_text_size(t)[0]
        max_w = max(max_w, w)

    pad_x = 8
    pad_y = 6
    box_w = max_w + 2 * pad_x
    box_h = len(lines) * line_height + 2 * pad_y

    # background box (semi-transparent dark)
    dpg.draw_rectangle(
        (x0, y0),
        (x0 + box_w, y0 + box_h),
        fill=(30, 30, 30, 210),
        color=(0, 0, 0, 0),
        parent=state.canvas_drawlist_id,
    )

    ty = y0 + pad_y + line_height
    for t in lines:
        dpg.draw_text(
            (x0 + pad_x, ty),
            t,
            color=(255, 255, 255, 255),
            size=14,
            parent=state.canvas_drawlist_id,
        )
        ty += line_height


# --------------------------------------------------------------------
# MOUSE / SELECTION LOGIC
# --------------------------------------------------------------------

def page_coord_from_mouse(
    state: ViewerState, mouse_pos: Tuple[float, float]
) -> Optional[Tuple[float, float]]:
    """
    Convert mouse position (screen) to page coordinates (original image space).
    Returns None if outside the drawn page rectangle.
    """
    ox, oy = state.canvas_origin
    scale = state.scale
    px, py = mouse_pos

    rel_x = px - ox
    rel_y = py - oy
    if rel_x < 0 or rel_y < 0:
        return None

    page_w_scaled = state.page_tex_w * scale
    page_h_scaled = state.page_tex_h * scale
    if rel_x > page_w_scaled or rel_y > page_h_scaled:
        return None

    img_x = rel_x / scale
    img_y = rel_y / scale
    return img_x, img_y


def find_roi_at_point(
    state: ViewerState, img_x: float, img_y: float
) -> Optional[ROI]:
    """
    Return the first ROI whose bounding box contains (img_x, img_y).
    """
    for roi in state.rois:
        if roi.x <= img_x <= roi.x + roi.w and roi.y <= img_y <= roi.y + roi.h:
            return roi
    return None


def on_canvas_click(state: ViewerState, sender, app_data, user_data):
    """
    Global mouse click handler.
    Only reacts if click is inside the canvas window AND inside the page image.
    """
    button = app_data.get("button", 0)
    mouse_pos = dpg.get_mouse_pos()

    # First: is the click inside the canvas window at all?
    cw_min = dpg.get_item_rect_min(state.canvas_window_id)
    cw_max = dpg.get_item_rect_max(state.canvas_window_id)
    if not (cw_min[0] <= mouse_pos[0] <= cw_max[0] and
            cw_min[1] <= mouse_pos[1] <= cw_max[1]):
        return

    # Right-click: clear selection
    if button == 1:  # 1 == right mouse button
        clear_selection(state)
        return

    # Left click: maybe select ROI
    pc = page_coord_from_mouse(state, mouse_pos)
    if pc is None:
        return

    img_x, img_y = pc
    roi = find_roi_at_point(state, img_x, img_y)
    if roi is None:
        return

    toggle_roi_selection(state, roi)


# --------------------------------------------------------------------
# SIDEBAR / SELECTION
# --------------------------------------------------------------------

def toggle_roi_selection(state: ViewerState, roi: ROI):
    rid = roi.id

    if rid in state.selected_ids:
        # deselect
        state.selected_ids.remove(rid)
        close_roi_card(state, rid)
    else:
        state.selected_ids.append(rid)
        open_roi_card(state, roi)

    redraw_canvas(state)


def clear_selection(state: ViewerState):
    state.selected_ids.clear()
    # delete all cards
    for rid, item in list(state.sidebar_cards.items()):
        if dpg.does_item_exist(item):
            dpg.delete_item(item)
    state.sidebar_cards.clear()
    redraw_canvas(state)


def open_roi_card(state: ViewerState, roi: ROI):
    """
    Create a new card in the sidebar for this ROI.
    """
    if roi.id in state.sidebar_cards:
        return

    parent = "sidebar_content"

    with dpg.group(parent=parent) as card_id:
        state.sidebar_cards[roi.id] = card_id

        col = label_color(roi.label)

        dpg.add_separator()
        dpg.add_spacer(height=2)
        dpg.add_text(
            f"{roi.label} — {roi.id}",
            color=(col[0], col[1], col[2], 255),
        )

        dpg.add_text(
            f"Block: {roi.block_id} | x={roi.x}, y={roi.y}, w={roi.w}, h={roi.h}"
        )

        dpg.add_spacer(height=4)
        dpg.add_input_text(
            multiline=True,
            default_value=(
                "Placeholder: Sefaria content will appear here.\n\n"
                "Later, this card will be wired to the Sefaria API\n"
                "based on ROI label + coordinates or user selection."
            ),
            width=-1,
            height=120,
        )

        dpg.add_spacer(height=4)

        def _close_card(sender, app_data):
            if roi.id in state.selected_ids:
                state.selected_ids.remove(roi.id)
            if roi.id in state.sidebar_cards:
                del state.sidebar_cards[roi.id]
            if dpg.does_item_exist(card_id):
                dpg.delete_item(card_id)
            redraw_canvas(state)

        dpg.add_button(label="Close", callback=_close_card)
        dpg.add_spacer(height=6)

    # auto-scroll sidebar to bottom when new card is added
    dpg.set_y_scroll(parent, dpg.get_y_scroll_max(parent))


def close_roi_card(state: ViewerState, roi_id: str):
    item = state.sidebar_cards.get(roi_id)
    if item and dpg.does_item_exist(item):
        dpg.delete_item(item)
    if roi_id in state.sidebar_cards:
        del state.sidebar_cards[roi_id]


def toggle_help_overlay(state: ViewerState):
    state.help_visible = not state.help_visible
    redraw_canvas(state)


# --------------------------------------------------------------------
# MAIN
# --------------------------------------------------------------------

def main():
    layout = load_layout(LAYOUT_JSON_PATH)
    print(f"Loaded layout for: {layout.page_image}")
    print(f"ROIs: {len(layout.rois)}")

    state = ViewerState(layout)
    build_gui(state)


if __name__ == "__main__":
    main()