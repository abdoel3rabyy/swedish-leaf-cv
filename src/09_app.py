"""Streamlit app for the Swedish Leaf classifier.   Run:  python -m streamlit run src/09_app.py   (Streamlit >= 1.27)"""

import contextlib
import importlib.util
import io
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st

SRC_DIR = Path(__file__).resolve().parent
PROJECT_DIR = SRC_DIR.parent
OUTPUT_DIR = PROJECT_DIR / "outputs"
DATA_DIR = PROJECT_DIR / "data" / "swedish_leaf"  # used only by the "Train now" button
MODEL_PATH = OUTPUT_DIR / "leaf_model.joblib"
IMAGE_TYPES = ["png", "jpg", "jpeg", "tif", "tiff", "bmp"]
NOISE_CHOICES = {"None": None, "Gaussian noise": "gaussian", "Salt & pepper noise": "salt_pepper"}
NOISE_SEED = 42


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------

@st.cache_resource
def load_trainer():
    """Load 08_train_eval.py once (it loads the whole pipeline: files 01 to 07)."""
    path = SRC_DIR / "08_train_eval.py"
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@st.cache_resource
def load_bundle():
    """Load the saved model, scaler and class names (None if the model was not trained yet)."""
    return trainer.load_model_bundle(MODEL_PATH) if MODEL_PATH.exists() else None


trainer = load_trainer()
pipeline = trainer.pipeline


# ----------------------------------------------------------------------------
# Small helpers (no Streamlit inside, so they are easy to test)
# ----------------------------------------------------------------------------

def decode_uploaded_image(file_bytes):
    """Bytes of an uploaded file -> image array (keeps 16 bit and alpha, like load_image in file 01)."""
    return cv2.imdecode(np.frombuffer(file_bytes, np.uint8), cv2.IMREAD_UNCHANGED)


def to_display(image):
    """Any image from the pipeline -> uint8 RGB (or gray) that Streamlit can show."""
    image = pipeline.io_utils.to_uint8(image)
    if image.ndim == 3 and image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
    if image.ndim == 3:
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def draw_leaf_outline(gray, leaf_mask):
    """Gray image + green outline of the leaf mask (RGB). Shows at a glance if segmentation is right."""
    rgb = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)
    contours, _ = cv2.findContours(leaf_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(rgb, contours, -1, (0, 255, 0), 1)
    return rgb


def thicken(binary_img):
    """Make thin lines (skeleton, boundaries) visible on screen by dilating them once."""
    return pipeline.morphology.apply_dilation(binary_img)


def show_row(items):
    """Show [(image, caption), ...] side by side."""
    for column, (image, caption) in zip(st.columns(len(items)), items):
        column.image(image, caption=caption, clamp=True)


# ----------------------------------------------------------------------------
# Page parts
# ----------------------------------------------------------------------------

def show_header():
    st.markdown(
        """
        <div style="padding:1.2rem 1.5rem;border-radius:14px;margin-bottom:1rem;
                    background:linear-gradient(120deg,#14532d,#22c55e);color:white;">
          <div style="font-size:1.9rem;font-weight:700;">Swedish Leaf Classifier</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_train_screen():
    """Shown when no trained model exists: one button runs 08_train_eval.py."""
    st.warning("No trained model found yet. Train it once, then the app is ready.")
    st.write(f"Data folder: `{DATA_DIR}`")
    if st.button("Train now"):
        log = io.StringIO()
        with st.spinner("Extracting features and training... this takes a minute"):
            with contextlib.redirect_stdout(log):
                trainer.main(DATA_DIR, OUTPUT_DIR)
        st.code(log.getvalue())
        st.cache_resource.clear()
        st.rerun()
    st.stop()


def choose_input():
    """Sidebar: upload a leaf image. Returns (image, file name), or (None, None) before any upload."""
    uploaded = st.sidebar.file_uploader("Upload a leaf image", type=IMAGE_TYPES)
    if uploaded is None:
        return None, None
    return decode_uploaded_image(uploaded.getvalue()), uploaded.name


def show_prediction(steps, class_name, scores):
    """Predicted class, next to the image with the detected leaf outlined in green."""
    left, right = st.columns([1, 1])
    left.image(draw_leaf_outline(steps["smoothed"], steps["leaf_mask"]), width=320,
               caption="What the program sees (green line = detected leaf)", clamp=True)
    right.metric("Predicted class", class_name)


def show_steps(steps):
    info = steps["leaf_info"]
    st.markdown("#### 1. Preprocessing")
    show_row([(to_display(steps["original"]), "Original"), (steps["gray"], "Gray, fixed size"),
              (steps["working_gray"], "After noise (if any)"), (steps["smoothed"], "After denoise filter")])
    st.caption("Gray-level histogram of the image")
    st.bar_chart(pd.Series(steps["histogram"].ravel()))

    st.markdown("#### 2. Four ways to segment")
    segmentations = steps["segmentations"]
    show_row([(segmentations["global"], "Global threshold"), (segmentations["otsu"], "Otsu (used)"),
              (segmentations["adaptive"], "Adaptive threshold"), (segmentations["region"], "Region growing")])

    st.markdown("#### 3. Cleaning the mask")
    show_row([(steps["otsu_mask"], "Otsu mask"), (steps["cleaned_mask"], "Opening + closing + fill holes"),
              (steps["leaf_mask"], "Largest component = the leaf"),
              (thicken(steps["isolated_pixels"]), "Isolated pixels (hit-or-miss)")])
    isolated_count = int((steps["isolated_pixels"] > 0).sum())
    st.write(f"Leaf area: **{info['area']}** pixels, bounding box: {info['bbox']}")
    st.write(f"Isolated pixels found by hit-or-miss: **{isolated_count}** "
             "(single noise pixels that the opening step removes; 0 means the mask was already clean).")

    st.markdown("#### 4. Shape")
    boundaries = steps["boundaries"]
    show_row([(boundaries["internal"], "Internal boundary"), (boundaries["external"], "External boundary"),
              (steps["hull_mask"], "Convex hull"), (thicken(steps["skeleton"]), "Skeleton")])

    st.markdown("#### 5. Edges")
    show_row([(steps["sobel"]["magnitude_u8"], "Sobel"), (steps["prewitt"]["magnitude_u8"], "Prewitt"),
              (steps["canny"], "Canny")])

    st.markdown("#### 6. Chain code of the leaf boundary")
    code = steps["chain_code"]
    st.write(f"Length: **{len(code)}** steps. First 60 directions (0 to 7):")
    st.code("".join(str(c) for c in code[:60]))


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------

def main():
    st.set_page_config(page_title="Swedish Leaf Classifier", layout="wide")
    show_header()

    bundle = load_bundle()
    if bundle is None:
        show_train_screen()

    st.sidebar.title("Settings")
    image, name = choose_input()
    noise_name = st.sidebar.selectbox("Add noise to the image", list(NOISE_CHOICES))
    denoise_method = st.sidebar.selectbox("Denoise filter", ["median", "gaussian"])
    st.sidebar.caption("Tip: median removes salt & pepper noise much better. Gaussian filter suits Gaussian noise.")

    if image is None:
        st.info("Upload a leaf image from the left side to start.")
        return

    class_name, scores, steps = trainer.predict_image(
        bundle, image, noise_type=NOISE_CHOICES[noise_name], seed=NOISE_SEED, denoise_method=denoise_method)

    leaf_found = steps["leaf_info"]["area"] >= pipeline.MIN_LEAF_FRACTION * steps["gray"].size
    if not leaf_found:
        st.error("No leaf was found in this image, so the prediction is not reliable.")
    show_prediction(steps, class_name, scores)

    st.header("Image processing steps")
    show_steps(steps)


main()