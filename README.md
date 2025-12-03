Below is a summary of all the work I’ve been doing over the past weeks.  
(Our professor said we can work with ChatGPT as long as we acknowledge when we used it — this summary exists here *instead of embedding the actual chat*, because the conversation was far too large for ChatGPT to generate a viewable share link.)

I hadn’t documented anything until now because I was constantly pulled into different unfinished pieces of the pipeline, all mixed together inside one huge, messy prototype directory. I was experimenting with so many features at once that nothing felt ready to push publicly.

Now that everything is separated into clear tracer-bullet directories, I’m planning to refine each part into proper features for our upcoming demo. This document shows the work I’ve completed so far for the **User Upload** tracer-bullet requirement. The segmentation and bounding-box research here is what will allow us to automatically break any uploaded Talmudic document into meaningful sections — for example, extracting the central Gemara block to run through the Hebrew Tesseract OCR model, while the side Rashi/Tosafot regions are sent to our community Pnimim Rashi OCR model. That’s just one example of why structured segmentation is so important for our pipeline.

I recommend running the code in **attempts 0–4** to visually see the progression from early experiments to the final working segmentation engine. Some of those early GUIs (for tuning morphology) were actually really fun and helpful.  
**Attempt 5** is where I began exploring GUI viewer interfaces. The segmentation engine itself is already finalized in Attempt 4 — Attempt 5 is about demoing **viewer options** on top of the JSON/ROIs produced by `full2.py`.

---

# MarehMakom Page Segmentation (Research Prototype)

This project explores how to take a scanned **daf page** (Gemara with Rashi, Tosafot, side notes, etc.) and break it into **structured regions** that can later be read by OCR and used in an AI-powered search engine.

The goal:  
**Turn one huge picture of a daf into smaller, meaningful pieces**  
(Gemara block, Rashi block, Tosfos block, side notes, page number, etc.)

This README explains the full journey:

* starting with simple ideas that didn’t fully work,
* understanding *why* each approach did or didn’t work,
* and ending with a **stable, practical segmentation engine** (`full2.py`) that produces accurate, labeled regions.

It is written **simply and clearly**, so even if you don't know computer vision, morphological operations, or "projection profiles," you'll still understand the concepts and the reasoning.

---

# 📌 Why We’re Segmenting Daf Pages

A daf page has a **very distinct layout**:

* The center is Gemara.
* Left/right sides are Rashi and Tosafot.
* There are sometimes top/bottom notes.
* All of these sections are separated by **white space gutters** (the blank vertical and horizontal gaps).

Humans immediately see this layout.

A computer… does not.

So we need a system that:

1. Reads an image of the page,
2. Finds the meaningful regions,
3. Cuts them out cleanly,
4. Labels them (Gemara, Rashi, Tosafot),
5. Saves everything for OCR and indexing.

---

# 📌 The Evolution of Approaches

*(This is the “story of the project” section — extremely important.)*

This project developed through **four major attempts**, each one teaching something new.

Below is the entire journey explained simply.

---

# 🟦 Attempt 0 — “Try everything: EAST model vs simple image processing”

Directory: `attempt0-approaches/`

### What we tried

Two things:

1. **EAST** — a deep-learning model trained to find text in photos

   * Example input: street signs, shop windows, random photos with text  
   * Output: lots of small rectangles marking each text piece

2. **Morphology + Contours** — simple image processing

   * No AI  
   * Looks at black/white shapes in the image  
   * Groups connected ink blobs into rectangles

### What we learned

#### 💡 Why EAST wasn’t ideal for daf pages

EAST is trained on **scene text**, meaning:

* Signs  
* Posters  
* Big letters in everyday images  
* Single lines of text  
* Random backgrounds

A daf page is the *opposite*:

* Extremely dense text  
* Many columns  
* Tiny whitespace  
* Highly structured layout

So EAST gave **hundreds of tiny boxes**, not meaningful regions.  
Great for photos → *not great for pages*.

But we will still use EAST later for **camera-uploaded images**, because it handles low-quality uploads better.  
Just not for our PDF/scanned daf segmentation.

#### 💡 Why simple morphology surprised us

Morphology = operations like “make black regions thicker” or “fill in small holes.”

It turns out that daf pages respond really well to:

* Threshold → make text pure black and background pure white  
* Invert → make text white on black  
* Slight dilation → connect letters into text groups  
* Find contours → outline the connected shapes

This already produced pretty good text blocks.

But the blocks weren’t consistent.  
Sometimes they merged together.  
Sometimes they broke lines into many parts.  
Still too **ink-driven**, and not **layout-driven**.

---

# 🟩 Attempt 1 — “Let’s tune the morphology properly”

Directory: `attempt1-segmentation/`

We built a GUI where you could **slide bars** to interactively adjust:

* threshold value  
* kernel width (how much to spread ink horizontally)  
* minimum box size  
* etc.

This made it obvious that:

> Daf pages behave *predictably* when you tune morphology carefully.

But it still suffered from the same core limitation:  
👉 **It groups things by ink blobs, not by the page’s actual layout.**  
It does NOT “understand” columns or gutters.

---

# 🟧 Attempt 2 — “Separate outer layout from inner segmentation”

Directory: `attempt2-tweaking/`

This is where things became smarter.

### Key insight

Instead of treating the page as one giant blob of text:

* **First** find **big regions** (outer layout)  
* **Then** analyze each region separately (inner segmentation)

### What changed

* We created a script that finds only **large layout blocks**.  
* We created a **Morphology Lab GUI**, which allowed interactive experimentation inside a block.

This split was crucial.

We realized:

> “Block-level segmentation” and “within-block segmentation” need different parameters.

This was a major conceptual upgrade.

---

# 🟪 Attempt 3 — “Stop looking at ink. Start looking at whitespace.”

Directory: `attempt3-whole-page/`

THIS is the breakthrough.

Instead of grouping ink, we started detecting **gutters**.

### Gutters = blank vertical or horizontal strips

Example:

* The vertical gap between Rashi and Gemara  
* The horizontal gap above a header  
* The whitespace between two top notes

Humans instantly understand gutter structure.  
Computers can too — using **projection profiles**.

### Projection profiles (explained simply)

Take every column, and count how much ink is in that column.

* If a column has a lot of ink → it’s text  
* If a column has almost none → it’s a vertical gutter

Do the same for rows.

### Using this:

1. Find vertical gutters → split page into vertical strips  
2. In each strip, find horizontal gutters → split into blocks  
3. These blocks match the **true layout of the daf**

This approach is **layout-aware** rather than **text-blob-aware**, and suddenly segmentation made sense.

### Inner segmentation (L-shape)

Inside a big block (the Gemara/Rashi/Tosfos region):

* Threshold + close (same as before)  
* Find major connected components  
* Sort left → right  
* Use position to guess the label:
  * Left       → Rashi  
  * Middle     → Gemara  
  * Right      → Tosfos  

Huge improvement.

---

# 🟥 Attempt 4 — “Combine everything into a robust final system”

Directory: `attempt4-finalized/`  
Main file: `full2.py` (BEST version)

This is the production-ready version of the prototype.

### What this final system does

1. **Whole page → Projection blocks**  
   (Split by whitespace gutters)

2. For each block:

   * If the block is **large enough**, run inner segmentation  
     (detect Rashi/Gemara/Tosfos using L-shape + morphology)  
   * If the block is **small** (e.g., page numbers, tiny notes),  
     treat it as a single rectangular ROI

3. Save everything:

   * `blocks/` → the outer rectangular blocks  
   * `rois/` → the inner components (Gemara, Rashi, Tosfos, etc.)  
     each as a **BGRA PNG** (transparent background = exact shape of text)  
   * A clean JSON containing:
     * Page block positions  
     * ROI positions  
     * ROI labels  
     * File paths  

### Why this Version Works So Well

* It ignores tiny garbage by using minimum area ratios  
* It caps the number of inner components to prevent over-segmentation  
* It uses fallback rules so nothing ever fails  
* It heavily uses whitespace gutters (the key to daf layout)  
* It creates downstream-friendly, structured JSON for OCR pipelines

This version is stable, predictable, and ready to plug into the next stage: OCR + RAG + interactive UI.

---

# 🟫 Attempt 5 — GUI Viewers

Directory: `attempt5-GUI/`

These scripts don’t change the segmentation engine — they simply **visualize the regions produced by `full2.py`**.  
They load the layout JSON created by the finalized pipeline and let a user click on regions, inspect ROIs, or just watch the page being transformed.

There are three main styles:

### 1. CV-native viewers (`attempt5-GUI/CV-native/`)

* **`roi_inspector.py`**  
  * Pure OpenCV ROI inspector.  
  * Shows the full daf with colored ROI outlines.  
  * Clicking a region opens a popup window with that ROI’s crop and placeholder text.  
  * Useful for quick debugging and checking that block/ROI labels match expectations.

* **`cinematic_pipeline.py`**  
  * A “cinematic” OpenCV window that animates the whole pipeline:  
    original → grayscale → thresholded → morphology mask → projection blocks → zoom into a main block → inner segmentation overlay.  
  * Runs once, then lets the user replay the animation.  
  * Meant as a visual explanation of what `full2.py` is doing under the hood.

### 2. `dearpy_gui.py` — Desktop app–style viewer

* Left side: daf image with clickable ROI outlines.  
* Right side: scrollable sidebar where each clicked ROI becomes a card with metadata and placeholder Sefaria text.  
* Intended as a foundation for a richer moderation/editor tool later.
* Currently needs a bit of work but should be noted as a pythonic gui/window option

### 3. `lowkey_flask_approach.py` — Simple web-based viewer

* Runs in the browser using Flask + HTML/CSS.  
* Overlays clickable ROI rectangles on the image.  
* A right-hand info panel updates when a region is clicked.  
* Currently the cleanest viewer for demos, since it looks like a small web app.

Together, these GUIs demonstrate that the layout JSON from Attempt 4 is not just “offline data” — it can be viewed, inspected, and turned into interactive tools, which is the bridge toward a real user-facing MarehMakom interface.

---

# 📌 Future Feature: EAST for Camera Uploads

Although EAST wasn’t great for scanned daf pages, it *is* helpful for:

* Low-quality phone photos  
* Angled images  
* Curved pages  
* Lighting problems  
* On-the-fly bounding boxes  

So:

* **Scanned PDFs → `full2.py` projection pipeline** (best quality)  
* **User phone uploads → EAST-based preprocessing** (robust to bad photos)

This hybrid strategy gives us the best of both worlds.

---

# 🤖 Current Recommended File to Run

```bash
python attempt4-finalized/full2.py
```

This will generate:

```
LayoutFull/
   <pagename>/
      projection_blocks.png
      blocks/
         block_00.png
         block_01.png
         ...
      rois/
         block00_roi_00_gemara.png
         block00_roi_01_rashi.png
         ...
      <pagename>_layout_full.json
```

---

# 📌 In Summary

**The project journey:**

1. Try off-the-shelf deep learning → not suited for daf typography
2. Try simple morphology → promising but not layout-aware
3. Introduce GUI tuning → better understanding of morphology limits
4. Think hierarchically (outer vs inner blocks)
5. Discover projection segmentation → real layout understanding
6. Add inner segmentation → meaningful ROIs (Rashi/Gemara/Tosfos)
7. Add heuristics & fallbacks → reliable final pipeline (`full2.py`)
8. Plan hybrid system with EAST for photo uploads

This README is meant to tell the full story cleanly both for you my teamate and our professor for our logs, and future contributors or curious onlookers.