import base64
import io
import numpy as np
import streamlit.components.v1 as components
from matplotlib.patches import Polygon

# create before/after slider 
def compare(left, right, label_left="original", label_right="processed"):
    """A before/after slider: `left` on the left, `right` on the right.

    streamlit-image-comparison would do this, but it loads juxtapose from
    cdn.knightlab.com/libs/juxtapose/LATEST while the package itself is pinned
    at 0.0.4, and current juxtapose collapses its container to 100x100. This is
    the same thing in plain CSS, with nothing fetched from a CDN.
    """
    def b64(im):
        buf = io.BytesIO(); im.convert("RGB").save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    right = right.resize(left.size)
    w, h = left.size
    shown_h = int(700 * h / w)
    cap = ("position:absolute;top:8px;background:rgba(0,0,0,.6);color:#fff;"
           "padding:2px 8px;font:13px sans-serif;border-radius:3px")
    components.html(f"""
      <div style="position:relative;max-width:700px">
        <img src="data:image/png;base64,{b64(left)}" style="width:100%;display:block">
        <img id="top" src="data:image/png;base64,{b64(right)}"
             style="width:100%;position:absolute;top:0;left:0;clip-path:inset(0 0 0 50%)">
        <span style="{cap};left:8px">{label_left}</span>
        <span style="{cap};right:8px">{label_right}</span>
        <input type="range" min="0" max="100" value="50" style="width:100%;margin-top:6px"
               oninput="document.getElementById('top').style.clipPath=
                        'inset(0 0 0 '+this.value+'%)'">
      </div>
    """, height=shown_h + 50)

# create draw tile function (draws one satellite tile with red box around each kiln)
def draw_tile(ax, img, tile_boxes):
    ax.imshow(img)
    for _, b in tile_boxes.iterrows():
        corners = [(b[f"x{k}"], b[f"y{k}"]) for k in range(1, 5)]   # (x, y) pairs
        ax.add_patch(Polygon(corners, closed=True, fill=False, edgecolor="red", lw=1.5))
    ax.axis("off")

# occlude function
def occlude(model, img, cls, patch=3):
    """Slide a blank patch over the image; record how far P(cls) falls."""
    base = model.predict_proba([img.ravel()])[0][cls]
    sal, r = np.zeros(img.shape), patch // 2
    for i in range(img.shape[0]):
        for j in range(img.shape[1]):
            t = img.copy()
            t[max(0, i - r):i + r + 1, max(0, j - r):j + r + 1] = 0
            sal[i, j] = base - model.predict_proba([t.ravel()])[0][cls]
    return sal