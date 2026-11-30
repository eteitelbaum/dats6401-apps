# app_kiln_browser.py — Week 8: brick kilns in Sentinel-2 imagery (SentinelKilnDB)
# Run with:  streamlit run app_kiln_browser.py
import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from PIL import Image
import pandas as pd
from pathlib import Path
from helpers import draw_tile, occlude
import joblib

st.set_page_config(page_title="Brick kilns", initial_sidebar_state="expanded")

DATA = Path(__file__).parent / "data"

@st.cache_data
def load():
    tiles = pd.read_csv(DATA / "kiln_tiles.csv", index_col="tile")
    boxes = pd.read_csv(DATA / "kiln_boxes.csv")
    s = np.load(DATA / "kiln_sample.npz")
    return tiles, boxes, s["images"], s["tile"]

@st.cache_resource
def load_model():
    m = joblib.load(DATA / "kiln_model.joblib")
    return m["model"], m["acc"]

tiles, boxes, images, sample_tile = load()
clf, acc = load_model()

st.title("Brick Kiln Image Analysis")

# tile picker in the sidebar, so Browse and Saliency show the same tile
with st.sidebar:
    cls = st.selectbox("Class", ["FCBK", "Zigzag", "CFCBK", "none"])
    idxs = np.where(tiles.cls.loc[sample_tile] == cls)[0]
    i = st.slider("Image #", 0, len(idxs) - 1, 0)
k = idxs[i]               # position in `images`
img = images[k]
t = sample_tile[k]        # tile id, for `tiles` and `boxes`

tab1, tab2, tab3, tab4 = st.tabs(["Browse", "Structure", "Saliency", "About"])

with tab1:
    m1, m2, m3 = st.columns(3)
    m1.metric("Kilns", int(tiles.n_kilns[t]))
    m2.metric("Roughness", f"{tiles.rough[t]:.1f}")
    m3.metric("Mean R/G/B", f"{tiles.mean_r[t]:.0f} / {tiles.mean_g[t]:.0f} / {tiles.mean_b[t]:.0f}")
    c1, c2 = st.columns(2)
    with c1:
        fig, ax = plt.subplots(figsize=(4, 4))
        draw_tile(ax, img, boxes[boxes.tile == t])
        fig.subplots_adjust(0, 0, 1, 1)
        st.pyplot(fig)
    with c2:
        st.map(tiles.loc[[t], ["lat", "lon"]], zoom=4, height=345)

with tab2:
    kiln = tiles.has_kiln.loc[sample_tile].to_numpy()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3), sharey=True)
    for c, (ax, name) in enumerate(zip(axes, ["Red", "Green", "Blue"])):
        ax.hist(images[kiln][..., c].ravel(), bins=64, range=(0, 255),
                histtype="step", density=True, label="kiln")
        ax.hist(images[~kiln][..., c].ravel(), bins=64, range=(0, 255),
                histtype="step", density=True, label="no kiln")
        ax.set_title(name)
    axes[2].legend()
    st.pyplot(fig)
    st.caption("How bright the pixels are in each color channel, pooling every pixel of the "
               "1,081 kiln tiles and 400 kiln-free tiles in the sample. Each curve is scaled to "
               "the same area, so the two groups compare directly despite their different sizes. "
               "Kiln-free tiles are brighter and more spread out in all three channels. A kiln "
               "covers about 0.5% of a tile, too little to move these curves, so the difference "
               "comes from the land around the kilns. (The tile picker in the sidebar does not "
               "apply to this tab.)")

with tab3:
    st.caption("Left: the tile with labeled kilns (red). Right: the occlusion map. "
               "Brighter = hiding that 3×3 patch lowered the model's kiln probability more. "
               "If the model is finding kilns, the bright spots should sit inside the red boxes.")

    img64 = np.asarray(Image.fromarray(img).convert("L").resize((64, 64), Image.BILINEAR)) / 255.0
    sal = occlude(clf, img64, 1)                     # 1 = the "kiln" class
    p = clf.predict_proba([img64.ravel()])[0][1]     # this tile's kiln probability

    st.metric("Model's kiln probability for this tile", f"{p:.0%}")

    fig, (a0, a1) = plt.subplots(1, 2, figsize=(8, 4))
    tb = boxes[boxes.tile == t]
    draw_tile(a0, img, tb)
    draw_tile(a1, img, tb)
    a1.imshow(sal, cmap="inferno", alpha=0.55, vmin=0, extent=(0, 128, 128, 0))
    st.pyplot(fig)

    st.caption(f"Model: logistic regression on 64×64 grayscale tiles, all 18,492 tiles "
               f"(70% train / 30% test). Test accuracy {acc:.0%}; always guessing "
               f"'kiln' would get 56%.")
with tab4:
    st.markdown("""
### Brick kilns in South Asia

South Asia's "Brick Belt," across Pakistan, northern India, Nepal, and Bangladesh, has tens of
thousands of brick kilns. They are a major source of air pollution and a well-documented site of
bonded and child labor. Mapping them from satellite imagery is an established line of research:
kilns have been counted to estimate where forced labor happens (Boyd et al. 2018; Foody et al.
2019) and mapped with deep learning to support regulation (Lee et al. 2021). The SentinelKilnDB
benchmark used here uses detectors that do a good job of finding kilns (Mondal et al. 2025).

### Purpose of this app

This app looks at whether a model can score well at finding kilns **for the wrong reasons**.
Kiln tiles and kiln-free tiles may differ in overall color and texture, and a model can learn
those differences in place of the kiln itself. The app compares the two groups' color and
texture, trains a simple classifier, and uses occlusion maps to show where in each tile the
classifier looks.

### Data

**SentinelKilnDB** (Mondal et al., NeurIPS 2025 Datasets & Benchmarks): Sentinel-2 RGB tiles,
128 × 128 px at 10 m per pixel, from the 2023–24 dry season, with hand-checked bounding boxes for
three kiln types: FCBK (fixed-chimney), CFCBK (circular), and Zigzag. I used the dataset's
test split as my whole dataset: 18,492 tiles, 10,278 with at least one kiln and 8,214 without
(12,819 kilns in all). Browse and Structure use a sample of up to 400 tiles per class (1,481).

### The tabs

- *Browse:* tiles by kiln type, with the labeled boxes drawn in red. Kilns are tiny, about
  9 px across, or 0.5% of a tile.
- *Structure:* the red, green, and blue pixel distributions of kiln and kiln-free tiles.
  Kiln-free tiles are brighter and more spread out in all three channels (median pixel value
  ~93 vs. ~66). A kiln covers too few pixels to move these curves, so the difference comes from
  the *surroundings*. Kiln tiles are dry-season farmland and villages; kiln-free tiles include
  water, cloud, desert, and hills. About a quarter of kiln-free tiles look like colored static,
  rougher than 99% of kiln tiles.
- *Saliency:* a logistic regression (kiln vs. no kiln) on 64 × 64 grayscale tiles. An occlusion
  map then shows where the model looks: hide each 3 × 3 patch and record how much the kiln
  probability falls. The model beats guessing (68% vs. 56%), but its map is scattered across the whole tile and does
  not pick out the boxes, even on tiles it calls kilns with high confidence.

### Results

The model separates kiln tiles from kiln-free tiles mostly by **background** (overall brightness
and texture), not by the kiln. This is a shortcut, the same failure as the class demo's stamped
3s, here in real data. Part of the cause is the model: logistic regression learns one weight per
pixel position, and kilns can be anywhere in a tile, so it cannot learn what a kiln looks like.
Part is the data: the kiln-free tiles come from different kinds of places than the kiln tiles.

### Limitations

- Neighboring tiles overlap by 30 px, so the same ground can land in both the training and
  test sets. A random split likely overstates accuracy.
- Grayscale at 64 × 64 throws away color and halves the resolution of an already-tiny object.
- Occlusion fills the patch with black, which is itself unusual in these images.

### Next steps

1. *Try a convolutional model.* Use a small CNN applies the same detector everywhere in the tile, so it
   can learn a kiln once and find it anywhere. Comparing its occlusion maps with this one is the
   obvious next test.
2. *Try the paper's models on university hardware.* SentinelKilnDB benchmarks detectors such as
   YOLO, RT-DETR, and remote-sensing foundation models (TerraMind scores best), trained on
   A100 GPUs. Running them on a university GPU cluster, with Grad-CAM or occlusion on their
   outputs, would show whether the strongest models look at the kiln or also rely on shortcuts.
3. *Fairer negatives.* Match kiln-free tiles to kiln tiles by region and land cover, and drop
   the static-like tiles, so a model can't win on background alone.

### References

- Boyd, D. S., et al. (2018). Slavery from space. *ISPRS Journal of Photogrammetry and Remote
  Sensing*, 142, 380–388.
- Foody, G. M., et al. (2019). Earth observation and machine learning to meet SDG 8.7.
  *Remote Sensing*, 11(3), 266.
- Lee, J., et al. (2021). Scalable deep learning to identify brick kilns and aid regulatory
  capacity. *PNAS*, 118(17), e2018863118.
- Mondal, R., et al. (2025). SentinelKilnDB: A large-scale dataset and benchmark for OBB brick
  kiln detection in South Asia using satellite imagery. *NeurIPS Datasets & Benchmarks*.
""")
