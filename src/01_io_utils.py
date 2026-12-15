from pathlib import Path

import cv2
import numpy as np


def validate_uint8_image(img, name="image"):
    """Check that img is a NumPy array of type uint8 and return it unchanged."""
    if not isinstance(img, np.ndarray):
        raise TypeError(f"{name} must be a NumPy array, got {type(img).__name__}")
    if img.dtype != np.uint8:
        raise ValueError(f"{name} must be uint8 (0-255), got {img.dtype}")
    return img


def to_uint8(img):
    """Convert any image to uint8 with values in 0-255 (uint8 input is returned unchanged)."""
    if img.dtype == np.uint8:
        return img
    if np.issubdtype(img.dtype, np.integer):
        # Scale by the full range of the type, e.g. 65535 -> 255 for uint16.
        max_value = np.iinfo(img.dtype).max
        return cv2.convertScaleAbs(img, alpha=255.0 / max_value)
    # Float images: map the smallest value to 0 and the largest to 255.
    return cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)


def load_image(image_path):
    """Read an image file and return it as a NumPy array, unchanged."""
    img = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise ValueError(f"Could not read image: {image_path}")
    return img

def inspect_image(img):
    """Return height, width, channels, dtype, and bit depth of an image."""
    if img.ndim == 2:
        height, width = img.shape
        channels = 1
    else:
        height, width, channels = img.shape

    bits_per_channel = img.dtype.itemsize * 8
    return {
        "height": height,
        "width": width,
        "channels": channels,
        "dtype": str(img.dtype),
        "bits_per_channel": bits_per_channel,
        "bits_per_pixel": bits_per_channel * channels,
    }


def convert_to_grayscale(img):
    """Convert a BGR, BGRA, or gray image to a 2D uint8 grayscale image (0-255)."""
    img = to_uint8(img)
    if img.ndim == 2:
        return img.copy()
    if img.shape[2] == 4:
        return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)
    if img.shape[2] == 1:
        return img[:, :, 0].copy()
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def resize_image(img, size=(128, 128)):
    """Resize an image to size = (width, height) using area interpolation."""
    return cv2.resize(img, size, interpolation=cv2.INTER_AREA)


def resize_and_grayscale(img, size=(128, 128)):
    """Convert to uint8 grayscale, then resize to size = (width, height)."""
    gray = convert_to_grayscale(img)
    return resize_image(gray, size)


def save_image(img, output_path):
    """Save a uint8 image to output_path, creating missing folders. Use .png for masks."""
    validate_uint8_image(img, "img")
    out_path = Path(output_path)
    if not out_path.suffix:
        out_path = out_path.with_suffix(".png")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), img):
        raise ValueError(f"Could not save image: {output_path}")
    return out_path


def compute_histogram(gray_img):
    """Return the 256-bin histogram of a 2D uint8 grayscale image."""
    validate_uint8_image(gray_img, "gray_img")
    if gray_img.ndim != 2:
        raise ValueError(f"gray_img must be 2D grayscale, got shape {gray_img.shape}")
    return cv2.calcHist([gray_img], [0], None, [256], [0, 256]).flatten()