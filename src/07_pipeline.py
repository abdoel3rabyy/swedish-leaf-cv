"""The full leaf pipeline. One function (run_pipeline) is used by training, testing and the app,
so every image is always processed in exactly the same way."""

import importlib.util
import zlib
from pathlib import Path

import numpy as np

SRC_DIR = Path(__file__).resolve().parent


def _load_module(file_name):
    """Load a sibling file such as 01_io_utils.py (a name starting with a digit cannot be imported)."""
    path = SRC_DIR / file_name
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


io_utils = _load_module("01_io_utils.py")
filters = _load_module("02_filters.py")
thresholding = _load_module("03_segmentation.py")
morphology = _load_module("04_morphology.py")
shape_edges = _load_module("05_shape_edges.py")
features = _load_module("06_features.py")

IMAGE_SIZE = (192, 192)            # (width, height) of the working image
DEFAULT_DENOISE_METHOD = "median"  # median 5 x 5 was the most stable for both noise types
MIN_LEAF_FRACTION = 0.10           # a leaf smaller than 10% of the image is treated as "no leaf found"

# Noise used to build the noisy test set.
NOISE_SETTINGS = {
    "gaussian": {"sigma": 20.0},
    "salt_pepper": {"salt_prob": 0.03, "pepper_prob": 0.03},
}


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------

def resize_with_padding(gray_img, size=IMAGE_SIZE):
    """Resize to fit inside size = (width, height) without changing the aspect ratio.

    The free space is filled with the background gray of the scan, so the leaf is never stretched.
    """
    height, width = gray_img.shape
    scale = min(size[0] / width, size[1] / height)
    resized = io_utils.resize_image(gray_img, (max(1, round(width * scale)), max(1, round(height * scale))))

    border_pixels = np.concatenate([resized[0], resized[-1], resized[:, 0], resized[:, -1]])
    canvas = np.full((size[1], size[0]), int(np.median(border_pixels)), dtype=np.uint8)
    top = (size[1] - resized.shape[0]) // 2
    left = (size[0] - resized.shape[1]) // 2
    canvas[top:top + resized.shape[0], left:left + resized.shape[1]] = resized
    return canvas


def preprocess_image(image, size=IMAGE_SIZE, keep_aspect=True):
    """Any image (BGR, BGRA, gray, 8 or 16 bit) -> 2D uint8 grayscale image of a fixed size."""
    gray = io_utils.convert_to_grayscale(image)
    if keep_aspect:
        return resize_with_padding(gray, size)
    return io_utils.resize_image(gray, size)


def add_noise(gray_img, noise_type, seed=None):
    """Add "gaussian" or "salt_pepper" noise (settings in NOISE_SETTINGS) to a grayscale image."""
    if noise_type == "gaussian":
        return filters.add_gaussian_noise(gray_img, seed=seed, **NOISE_SETTINGS["gaussian"])
    if noise_type == "salt_pepper":
        return filters.add_salt_and_pepper_noise(gray_img, seed=seed, **NOISE_SETTINGS["salt_pepper"])
    raise ValueError(f"noise_type must be 'gaussian' or 'salt_pepper', got {noise_type!r}")


def denoise_image(gray_img, method=DEFAULT_DENOISE_METHOD):
    """Smooth the image before segmentation: "median" (5 x 5) or "gaussian" (5 x 5, sigma 1)."""
    if method == "median":
        return filters.apply_median_filter(gray_img, 5)
    if method == "gaussian":
        return filters.apply_gaussian_filter(gray_img, (5, 5), 1.0)
    raise ValueError(f"method must be 'median' or 'gaussian', got {method!r}")


def segment_leaf(smoothed_gray):
    """Otsu -> opening -> closing -> fill holes -> keep the largest object.

    Returns a dict with the mask after every stage ("otsu", "cleaned", "leaf") and "info"
    (area, bbox, centroid of the leaf).
    """
    otsu_mask = thresholding.otsu_threshold(smoothed_gray)
    cleaned_mask = morphology.apply_opening(otsu_mask)
    cleaned_mask = morphology.apply_closing(cleaned_mask)
    cleaned_mask = morphology.fill_holes(cleaned_mask)
    leaf_mask, info = shape_edges.extract_largest_component(cleaned_mask)
    return {"otsu": otsu_mask, "cleaned": cleaned_mask, "leaf": leaf_mask, "info": info}


# ----------------------------------------------------------------------------
# The pipeline
# ----------------------------------------------------------------------------

def run_pipeline(image, noise_type=None, denoise_method=DEFAULT_DENOISE_METHOD, seed=None,
                 size=IMAGE_SIZE, keep_aspect=True, with_extras=True):
    """Run the whole pipeline on one image (a file path or an array) and return a dict of steps.

    Always returned:
      original, gray, working_gray (gray + noise), smoothed, otsu_mask, cleaned_mask,
      leaf_mask (0/255), leaf_info, features (160 values, see FEATURE_NAMES of 06_features.py)
    Only when with_extras=True (for the app and the report):
      image_info, histogram, segmentations (global / otsu / adaptive / region masks),
      boundaries (internal / external / morphological), hull_mask, skeleton, isolated_pixels,
      chain_code, sobel, prewitt (dicts from 05_shape_edges), canny
    """
    if isinstance(image, (str, Path)):
        image = io_utils.load_image(image)

    gray = preprocess_image(image, size, keep_aspect)
    working_gray = add_noise(gray, noise_type, seed) if noise_type else gray
    smoothed = denoise_image(working_gray, denoise_method)

    stages = segment_leaf(smoothed)
    leaf_mask = stages["leaf"]

    steps = {
        "original": image,
        "gray": gray,
        "working_gray": working_gray,
        "smoothed": smoothed,
        "otsu_mask": stages["otsu"],
        "cleaned_mask": stages["cleaned"],
        "leaf_mask": leaf_mask,
        "leaf_info": stages["info"],
        "features": features.extract_image_features(smoothed, leaf_mask),
    }

    if with_extras:
        hull_mask, _ = shape_edges.compute_convex_hull(leaf_mask)
        steps.update({
            "image_info": io_utils.inspect_image(image),
            "histogram": io_utils.compute_histogram(gray),
            "segmentations": {
                "global": thresholding.global_threshold(smoothed),
                "otsu": stages["otsu"],
                "adaptive": thresholding.adaptive_threshold(smoothed),
                "region": thresholding.region_growing_segmentation(smoothed),
            },
            "boundaries": morphology.extract_boundaries(leaf_mask),
            "hull_mask": hull_mask,
            "skeleton": shape_edges.compute_skeleton(leaf_mask),
            "isolated_pixels": shape_edges.apply_hit_or_miss(stages["otsu"]),
            "chain_code": features.eight_direction_chain_code(leaf_mask),
            "sobel": shape_edges.compute_sobel_edges(smoothed),
            "prewitt": shape_edges.compute_prewitt_edges(smoothed),
            "canny": shape_edges.compute_canny_edges(smoothed),
        })
    return steps


# ----------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------

def make_sample_processor(noise_type=None, denoise_method=DEFAULT_DENOISE_METHOD):
    """Return a function image_path -> feature vector, for build_feature_dataset / load_split_features."""
    def process_sample(image_path):
        image_path = Path(image_path)
        # The noise is different for every image but always the same for the same image.
        seed = zlib.crc32(f"{image_path.parent.name}/{image_path.name}".encode())
        result = run_pipeline(image_path, noise_type, denoise_method, seed, with_extras=False)
        if result["leaf_info"]["area"] < MIN_LEAF_FRACTION * result["gray"].size:
            print(f"Warning: no leaf found, image skipped: {image_path}")
            return None
        return result["features"]
    return process_sample


def build_clean_dataset(data_dir, denoise_method=DEFAULT_DENOISE_METHOD):
    """Features of data_dir/Train and data_dir/Test: x_train, x_test, y_train, y_test, scaler."""
    data_dir = Path(data_dir)
    return features.build_feature_dataset(
        data_dir / "Train", data_dir / "Test", make_sample_processor(None, denoise_method)
    )


def build_noisy_test_set(data_dir, scaler, noise_type, denoise_method=DEFAULT_DENOISE_METHOD):
    """Features of data_dir/Test after adding noise, scaled with the scaler fitted on the clean train set."""
    x_test, y_test = features.load_split_features(
        Path(data_dir) / "Test", make_sample_processor(noise_type, denoise_method)
    )
    if scaler is not None and len(x_test) > 0:
        x_test = scaler.transform(x_test)
    return x_test, y_test