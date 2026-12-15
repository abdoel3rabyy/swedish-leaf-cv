import cv2
import numpy as np
from scipy import ndimage


def get_structuring_element(shape="ellipse", ksize=(3, 3)):
    """Build a structuring element: shape is "rect", "ellipse", or "cross"; ksize = (width, height)."""
    shape_map = {
        "rect": cv2.MORPH_RECT,
        "ellipse": cv2.MORPH_ELLIPSE,
        "cross": cv2.MORPH_CROSS,
    }
    return cv2.getStructuringElement(shape_map[shape.lower()], ksize)


# Default 3 x 3 ellipse (a small cross): small enough to keep the leaf teeth.
DEFAULT_KERNEL = get_structuring_element("ellipse", (3, 3))


def apply_erosion(binary_img, kernel=DEFAULT_KERNEL, iterations=1):
    """Shrink the white foreground of a 0/255 mask."""
    return cv2.erode(binary_img, kernel, iterations=iterations)


def apply_dilation(binary_img, kernel=DEFAULT_KERNEL, iterations=1):
    """Grow the white foreground of a 0/255 mask."""
    return cv2.dilate(binary_img, kernel, iterations=iterations)


def apply_opening(binary_img, kernel=DEFAULT_KERNEL, iterations=1):
    """Erosion then dilation: removes small white specks and thin white bridges."""
    return cv2.morphologyEx(binary_img, cv2.MORPH_OPEN, kernel, iterations=iterations)


def apply_closing(binary_img, kernel=DEFAULT_KERNEL, iterations=1):
    """Dilation then erosion: fills small black gaps and short breaks."""
    return cv2.morphologyEx(binary_img, cv2.MORPH_CLOSE, kernel, iterations=iterations)


def fill_holes(binary_img):
    """Fill every black region of a 0/255 mask that is completely surrounded by white."""
    filled_mask = ndimage.binary_fill_holes(binary_img > 0)
    return filled_mask.astype(np.uint8) * 255


def extract_boundaries(binary_img, kernel=DEFAULT_KERNEL):
    """Return the internal, external, and morphological (gradient) boundaries of a 0/255 mask."""
    eroded = cv2.erode(binary_img, kernel)
    dilated = cv2.dilate(binary_img, kernel)
    return {
        "internal": cv2.subtract(binary_img, eroded),
        "external": cv2.subtract(dilated, binary_img),
        "morphological": cv2.subtract(dilated, eroded),
    }