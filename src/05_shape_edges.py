import cv2
import numpy as np
from skimage import morphology

# Hit-or-miss kernel: 1 = must be foreground, -1 = must be background, 0 = do not care.
# Default pattern: a white pixel whose 8 neighbors are all black (an isolated speck).
ISOLATED_PIXEL_KERNEL = np.array(
    [
        [-1, -1, -1],
        [-1, 1, -1],
        [-1, -1, -1],
    ],
    dtype=np.int8,
)

PREWITT_X_KERNEL = np.array([
        [-1, 0, 1],
        [-1, 0, 1],
        [-1, 0, 1]] , dtype=np.float32)

PREWITT_Y_KERNEL = np.array([
        [-1, -1, -1],
        [0 , 0 , 0 ],
        [ 1, 1, 1 ]] , dtype=np.float32)


def extract_largest_component(binary_img):
    """Keep only the largest 8-connected white region of a 0/255 mask.

    Returns (largest_mask, info). info holds num_components, area, bbox = (x, y, w, h),
    and centroid = (x, y). If the mask has no white pixels, the mask is all black and
    info is all zeros.
    """
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary_img, connectivity=8)
    if num_labels <= 1:
        empty_info = {"num_components": 0, "area": 0, "bbox": (0, 0, 0, 0), "centroid": (0.0, 0.0)}
        return np.zeros_like(binary_img), empty_info

    largest_label = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    largest_mask = np.where(labels == largest_label, 255, 0).astype(np.uint8)
    left, top, width, height, area = stats[largest_label]
    center_x, center_y = centroids[largest_label]
    info = {
        "num_components": int(num_labels - 1),
        "area": int(area),
        "bbox": (int(left), int(top), int(width), int(height)),
        "centroid": (float(center_x), float(center_y)),
    }
    return largest_mask, info


def compute_convex_hull(binary_img):
    """Fill the smallest convex shape around the largest object of a 0/255 mask.

    Returns (hull_mask, hull_contour). hull_contour is None if the mask is empty.
    """
    contours, _ = cv2.findContours(binary_img, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    hull_mask = np.zeros_like(binary_img)
    hull_contour = None
    if contours:
        largest_contour = max(contours, key=cv2.contourArea)
        hull_contour = cv2.convexHull(largest_contour)
        cv2.drawContours(hull_mask, [hull_contour], -1, 255, thickness=-1)
    return hull_mask, hull_contour


def compute_skeleton(binary_img):
    """Reduce a 0/255 mask to a connected one-pixel-wide skeleton (0/255)."""
    return morphology.skeletonize(binary_img > 0).astype(np.uint8) * 255


def apply_hit_or_miss(binary_img, kernel=ISOLATED_PIXEL_KERNEL):
    """Mark (255) every pixel where the foreground/background pattern in kernel matches."""
    return cv2.morphologyEx(binary_img, cv2.MORPH_HITMISS, kernel)


def _gradient_summary(gx, gy):
    """Combine horizontal and vertical derivatives into magnitude and direction."""
    magnitude = cv2.magnitude(gx, gy)
    return {
        "gx": gx,
        "gy": gy,
        "magnitude": magnitude,
        "magnitude_u8": cv2.normalize(magnitude, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8),
        "direction": np.degrees(np.arctan2(gy, gx)),
    }


def compute_sobel_edges(gray_img, ksize=3):
    """Sobel gradients of a grayscale image: gx, gy, magnitude, magnitude_u8, direction (degrees)."""
    gx = cv2.Sobel(gray_img, cv2.CV_64F, 1, 0, ksize=ksize)
    gy = cv2.Sobel(gray_img, cv2.CV_64F, 0, 1, ksize=ksize)
    return _gradient_summary(gx, gy)


def compute_prewitt_edges(gray_img):
    """Prewitt gradients of a grayscale image: gx, gy, magnitude, magnitude_u8, direction (degrees)."""
    gx = cv2.filter2D(gray_img, cv2.CV_32F, PREWITT_X_KERNEL)
    gy = cv2.filter2D(gray_img, cv2.CV_32F, PREWITT_Y_KERNEL)
    return _gradient_summary(gx, gy)


def compute_canny_edges(gray_img, low_threshold=50, high_threshold=150):
    """Thin binary (0/255) edge map from the full Canny detector."""
    return cv2.Canny(gray_img, low_threshold, high_threshold, apertureSize=3, L2gradient=True)