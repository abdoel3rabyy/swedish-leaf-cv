from pathlib import Path

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn.preprocessing import StandardScaler

# Chain code: step (dx, dy) between neighboring boundary points -> direction number (0-7).
DIRECTION_TO_CODE = {
    (1, 0): 0, (1, -1): 1, (0, -1): 2, (-1, -1): 3,
    (-1, 0): 4, (-1, 1): 5, (0, 1): 6, (1, 1): 7,
}

# GLCM: four directions (0, 45, 90, 135 degrees) at distance 1, and 8 gray levels.
GLCM_ANGLES = [0, -np.pi / 4, -np.pi / 2, -3 * np.pi / 4]
GLCM_LEVELS = 8

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# One name per value of the feature vector, in the same order as extract_image_features.
FEATURE_NAMES = (
    [f"chain_hist_{i}" for i in range(8)]
    + [f"diff_hist_{i}" for i in range(8)]
    + ["geom_area", "geom_perimeter", "geom_aspect_ratio", "geom_extent", "geom_solidity", "geom_circularity"]
    + [f"glcm_{name}_{stat}"
       for name in ("contrast", "homogeneity", "energy", "correlation", "entropy")
       for stat in ("mean", "std")]
    + [f"sift_{i}" for i in range(128)]
)


# ----------------------------------------------------------------------------
# Shape: chain code
# ----------------------------------------------------------------------------

def get_largest_contour(binary_img):
    """Return the boundary points of the largest white object of a 0/255 mask (None if empty)."""
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    return max(contours, key=cv2.contourArea)


def eight_direction_chain_code(binary_img):
    """Follow the outer boundary clockwise and return its 8-direction chain code (list of 0-7)."""
    contour = get_largest_contour(binary_img)
    if contour is None or len(contour) < 2:
        return []
    if cv2.contourArea(contour, oriented=True) < 0:
        contour = contour[::-1]
    points = contour[:, 0, :]
    closed_points = np.vstack([points, points[:1]])
    steps = np.diff(closed_points, axis=0)
    return [DIRECTION_TO_CODE[tuple(step)] for step in steps]


def normalize_chain_code(code):
    """Rotate the code so that it starts at the point giving the smallest sequence."""
    if not code:
        return []
    rotations = [code[index:] + code[:index] for index in range(len(code))]
    return min(rotations)


def differential_chain_code(code, connectivity=8):
    """Turning between consecutive moves: d_k = (c_k - c_(k-1)) mod 8. Rotation invariant."""
    return [(code[index] - code[index - 1]) % connectivity for index in range(len(code))]


def compute_shape_number(code):
    """Smallest rotation of the differential code (a start-point and rotation invariant name)."""
    return normalize_chain_code(differential_chain_code(code))


def chain_code_histogram(code, normalize=True):
    """Count how often each of the 8 directions (or turns) appears; returns 8 values."""
    histogram = np.bincount(np.asarray(code, dtype=np.int64), minlength=8).astype(np.float64)
    if normalize and histogram.sum() > 0:
        histogram = histogram / histogram.sum()
    return histogram


def extract_geometric_features(binary_img):
    """Return [area, perimeter, aspect_ratio, extent, solidity, circularity] of the largest object."""
    contour = get_largest_contour(binary_img)
    if contour is None or cv2.contourArea(contour) == 0:
        return np.zeros(6, dtype=np.float64)

    points = contour[:, 0, :]
    width, height = points.max(axis=0) - points.min(axis=0) + 1
    code = np.array(eight_direction_chain_code(binary_img))

    area = cv2.contourArea(contour)
    # Straight moves have length 1, diagonal moves have length sqrt(2).
    perimeter = np.sum(code % 2 == 0) + np.sqrt(2) * np.sum(code % 2 == 1)
    hull_area = cv2.contourArea(cv2.convexHull(contour))

    return np.array(
        [
            area,
            perimeter,
            width / height,                              # aspect ratio
            area / (width * height),                     # extent: how much of the box is filled
            area / hull_area,                            # solidity: low when the edge is serrated
            4 * np.pi * area / perimeter ** 2,           # circularity: 1 for a perfect circle
        ],
        dtype=np.float64,
    )


# ----------------------------------------------------------------------------
# Texture: GLCM on the leaf pixels only
# ----------------------------------------------------------------------------

def quantize_image(gray_img, levels=GLCM_LEVELS):
    """Map 0-255 gray values to 0..levels-1."""
    return (gray_img.astype(np.uint16) * levels // 256).astype(np.uint8)


def glcm_entropy(glcm):
    """Entropy of every GLCM (one value per distance and angle)."""
    safe_probabilities = np.where(glcm > 0, glcm, 1)
    return -np.sum(glcm * np.log(safe_probabilities), axis=(0, 1))


def extract_glcm_features(gray_img, binary_img, levels=GLCM_LEVELS):
    """Texture of the leaf only: mean and std over 4 directions of 5 GLCM properties (10 values)."""
    # Leaf pixels get levels 1..levels; background becomes level 0 and is dropped afterwards,
    # so the white background does not dominate the texture numbers.
    quantized = quantize_image(gray_img, levels) + 1
    quantized[binary_img == 0] = 0

    glcm = graycomatrix(
        quantized, distances=[1], angles=GLCM_ANGLES, levels=levels + 1,
        symmetric=True, normed=False,
    )
    glcm = glcm[1:, 1:].astype(np.float64)
    totals = glcm.sum(axis=(0, 1), keepdims=True)
    if np.any(totals == 0):
        return np.zeros(10, dtype=np.float64)
    glcm = glcm / totals

    properties = [graycoprops(glcm, name)[0] for name in ("contrast", "homogeneity", "energy", "correlation")]
    properties.append(glcm_entropy(glcm)[0])
    return np.array([[values.mean(), values.std()] for values in properties]).ravel()


# ----------------------------------------------------------------------------
# Local features: SIFT
# ----------------------------------------------------------------------------

def extract_sift_features(gray_img, binary_img):
    """Detect SIFT keypoints inside the leaf and average their descriptors into 128 values."""
    sift = cv2.SIFT_create()
    _, descriptors = sift.detectAndCompute(gray_img, binary_img)
    if descriptors is None:
        return np.zeros(128, dtype=np.float64)
    return descriptors.mean(axis=0).astype(np.float64)


# ----------------------------------------------------------------------------
# Feature vector and dataset
# ----------------------------------------------------------------------------

def extract_image_features(gray_img, binary_img):
    """Build the 160-value feature vector of one leaf from its gray image and its 0/255 mask."""
    chain = eight_direction_chain_code(binary_img)
    return np.concatenate([
        chain_code_histogram(chain),
        chain_code_histogram(differential_chain_code(chain)),
        extract_geometric_features(binary_img),
        extract_glcm_features(gray_img, binary_img),
        extract_sift_features(gray_img, binary_img),
    ]).astype(np.float64)


def load_split_features(split_dir, process_sample_fn):
    """Run process_sample_fn on every image of every class folder; return (features, labels)."""
    features = []
    labels = []
    for class_dir in sorted(path for path in Path(split_dir).iterdir() if path.is_dir()):
        for image_path in sorted(class_dir.iterdir()):
            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            feature_vector = process_sample_fn(image_path)
            if feature_vector is not None:
                features.append(feature_vector)
                labels.append(class_dir.name)
    return np.asarray(features, dtype=np.float64), np.asarray(labels)


def build_feature_dataset(train_dir, test_dir, process_sample_fn, scale=True):
    """Return x_train, x_test, y_train, y_test, scaler. The scaler is fitted on the train set only."""
    x_train, y_train = load_split_features(train_dir, process_sample_fn)
    x_test, y_test = load_split_features(test_dir, process_sample_fn)

    scaler = None
    if scale and len(x_train) > 0:
        scaler = StandardScaler()
        x_train = scaler.fit_transform(x_train)
        if len(x_test) > 0:
            x_test = scaler.transform(x_test)

    return x_train, x_test, y_train, y_test, scaler