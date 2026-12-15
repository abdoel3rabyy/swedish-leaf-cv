import cv2
import numpy as np
from skimage import segmentation


def global_threshold(gray_img, thresh=150, max_val=255, invert=True):
    """Binary mask from one fixed threshold; invert=True makes dark objects white."""
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray_img, thresh, max_val, flag)
    return mask


def otsu_threshold(gray_img, max_val=255, invert=True):
    """Binary mask with an automatic global threshold chosen by Otsu's method."""
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray_img, 0, max_val, flag + cv2.THRESH_OTSU)
    return mask


def adaptive_threshold(gray_img, max_val=255, method="mean", block_size=101, c_val=10, invert=True):
    """Binary mask with a local threshold: local mean (or Gaussian-weighted mean) minus c_val."""
    adaptive_methods = {
        "mean": cv2.ADAPTIVE_THRESH_MEAN_C,
        "gaussian": cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
    }
    flag = cv2.THRESH_BINARY_INV if invert else cv2.THRESH_BINARY
    return cv2.adaptiveThreshold(
        gray_img, max_val, adaptive_methods[method.lower()], flag, block_size, c_val
    )


def region_growing_segmentation(gray_img, seed=None, tolerance=40):
    """Grow a region from seed = (row, column); keep connected pixels within seed value +/- tolerance."""
    if seed is None:
        seed = (gray_img.shape[0] // 2, gray_img.shape[1] // 2)
    grown_region = segmentation.flood(gray_img, seed, tolerance=tolerance)
    return grown_region.astype(np.uint8) * 255