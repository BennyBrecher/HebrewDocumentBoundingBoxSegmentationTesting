import json
from pathlib import Path

from flask import Flask, render_template_string, send_file
from PIL import Image

# --- ADAPT THESE PATHS IF NEEDED -------------------------------------

BASE = Path("/Users/bennybrecher/PythonProjects/TestingBoundingBoxApproaches")

LAYOUT_JSON_PATH = (
    BASE
    / "Pictures"
    / "LayoutFull"
    / "image"
    / "image_layout_full.json"
)

# --------------------------------------------------------------------

app = Flask(__name__)

# Load layout once at startup
with open(LAYOUT_JSON_PATH, "r", encoding="utf-8") as f:
    layout = json.load(f)

IMAGE_PATH = Path(layout["image_path"])

# Get original pixel size so ROIs line up exactly
img_w, img_h = Image.open(IMAGE_PATH).size


def _flatten_rois(layout_data):
    """
    Take your full layout JSON and flatten to:
    [
      { element_id, block_id, label, x, y, w, h },
      ...
    ]
    where (x,y,w,h) are page coords.
    """
    flat = []
    for block in layout_data["blocks"]:
        b_id = block["id"]
        for roi in block["rois"]:
            bbox_page = roi["bbox_page"]  # [x,y,w,h]
            flat.append(
                {
                    "element_id": f"b{b_id}_r{roi['id']}",
                    "block_id": b_id,
                    "label": roi.get("label", "unknown"),
                    "x": bbox_page[0],
                    "y": bbox_page[1],
                    "w": bbox_page[2],
                    "h": bbox_page[3],
                }
            )
    return flat


ROIS = _flatten_rois(layout)

PAGE_TEMPLATE = r"""
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>MarehMakom Layout Viewer</title>
  <style>
    * { box-sizing: border-box; }
    body {
      margin: 0;
      padding: 16px;
      background: #111;
      color: #eee;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
      display: flex;
      gap: 16px;
    }

    #page-container {
      position: relative;
      background: #222;
      padding: 8px;
      border-radius: 8px;
      box-shadow: 0 0 12px rgba(0,0,0,0.6);
    }

    #daf-image {
      display: block;
      width: {{ width }}px;
      height: auto;
    }

    .roi {
      position: absolute;
      border: 2px solid rgba(255, 50, 50, 0.9);
      background: rgba(255, 50, 50, 0.15);
      cursor: pointer;
    }
    .roi:hover {
      background: rgba(255, 255, 0, 0.22);
    }
    .roi.selected {
      border-color: #00e0ff;
      background: rgba(0, 224, 255, 0.18);
      box-shadow: 0 0 8px rgba(0,224,255,0.7);
    }

    #info-panel {
      min-width: 260px;
      max-width: 320px;
      background: #181818;
      border-radius: 8px;
      padding: 12px 14px;
      box-shadow: 0 0 10px rgba(0,0,0,0.7);
    }

    #info-panel h2 {
      margin: 0 0 8px;
      font-size: 1.1rem;
    }

    #info-content {
      font-size: 0.9rem;
      line-height: 1.4;
    }

    code {
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      font-size: 0.8rem;
      padding: 2px 4px;
      background: #333;
      border-radius: 4px;
    }
  </style>
</head>

<body>
  <div id="page-container" style="width: {{ width }}px;">
    <img id="daf-image" src="/page_image" alt="Daf image">

    {% for r in rois %}
    <div class="roi"
         data-id="{{ r.element_id }}"
         data-label="{{ r.label }}"
         data-block="{{ r.block_id }}"
         style="left: {{ r.x }}px;
                top: {{ r.y }}px;
                width: {{ r.w }}px;
                height: {{ r.h }}px;">
    </div>
    {% endfor %}
  </div>

  <div id="info-panel">
    <h2>ROI details</h2>
    <div id="info-content">
      Click any highlighted region on the daf.<br>
      For now this just shows metadata.<br>
      Later, this is where we'll drop the Sefaria API content.
    </div>
  </div>

<script>
  const rois = document.querySelectorAll('.roi');
  const info = document.getElementById('info-content');

  rois.forEach(r => {
    r.addEventListener('click', () => {
      rois.forEach(o => o.classList.remove('selected'));
      r.classList.add('selected');

      const id    = r.dataset.id;
      const label = r.dataset.label;
      const block = r.dataset.block;

      info.innerHTML = `
        <p><strong>ROI:</strong> <code>${id}</code></p>
        <p><strong>Label:</strong> <code>${label}</code></p>
        <p><strong>Block index:</strong> <code>${block}</code></p>
        <hr>
        <p style="font-size:0.85rem; opacity:0.8;">
          Placeholder text panel.<br>
          Later we'll call the Sefaria API here using the
          ROI's daf coords to pull the right sugya / Rashi / Tosfos.
        </p>
      `;
    });
  });
</script>
</body>
</html>
"""


@app.route("/")
def index():
    return render_template_string(
        PAGE_TEMPLATE,
        width=img_w,
        height=img_h,
        rois=ROIS,
    )


@app.route("/page_image")
def page_image():
    # Serve the original daf image; browser never sees your filesystem paths.
    return send_file(IMAGE_PATH)


if __name__ == "__main__":
    # Run Flask directly: python viewer_app.py
    app.run(debug=True)