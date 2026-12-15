import cv2
import numpy as np


def add_gaussian_noise(gray_img, mean=0.0, sigma=15.0, seed=None):
    """Add Gaussian noise to a grayscale image and return a uint8 image (0-255)."""
    random_generator = np.random.default_rng(seed)
    noise = random_generator.normal(mean, sigma, gray_img.shape)
    # Work in float so values do not wrap around the uint8 range, then clip back.
    noisy_image = np.clip(gray_img.astype(np.float32) + noise, 0, 255)
    return noisy_image.astype(np.uint8)


def add_salt_and_pepper_noise(gray_img, salt_prob=0.02, pepper_prob=0.02, seed=None):
    """Set random pixels to 255 (salt) and 0 (pepper) and return a uint8 image."""
    random_generator = np.random.default_rng(seed)
    noisy_image = gray_img.copy()
    noise_mask = random_generator.random(gray_img.shape)
    noisy_image[noise_mask < pepper_prob] = 0
    noisy_image[noise_mask > 1.0 - salt_prob] = 255
    return noisy_image


def apply_mean_filter(gray_img, ksize=(3, 3)):
    """Smooth a grayscale image with a ksize = (width, height) averaging kernel."""
    average_kernel = np.ones((ksize[1], ksize[0]), dtype=np.float32) / (ksize[0] * ksize[1])
    return cv2.filter2D(gray_img, -1, average_kernel)


def apply_gaussian_filter(gray_img, ksize=(3, 3), sigma=1.0):
    """Smooth a grayscale image with a Gaussian kernel of size ksize = (width, height)."""
    return cv2.GaussianBlur(gray_img, ksize, sigma)


def apply_median_filter(gray_img, ksize=3):
    """Replace every pixel with the median of its ksize x ksize neighborhood."""
    return cv2.medianBlur(gray_img, ksize)


def manual_3x3_filter(patch_3x3, kernel_3x3, normalize=False):

    patch = np.asarray(patch_3x3, dtype=np.float64)
    kernel = np.asarray(kernel_3x3, dtype=np.float64)
    if patch.shape != (3, 3) or kernel.shape != (3, 3):
        raise ValueError("patch_3x3 and kernel_3x3 must both have shape (3, 3)")

    products = patch * kernel
    kernel_sum = float(np.sum(kernel))
    result = float(np.sum(products))
    if normalize and kernel_sum != 0:
        result = result / kernel_sum

    return {
        "products": products,
        "kernel_sum": kernel_sum,
        "result": result,
    }