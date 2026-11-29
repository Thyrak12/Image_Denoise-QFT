"""
Module: preprocessing.py
Milestone 1 — Image Preprocessing Pipeline
Team 03 - Quantum Image Denoising Using QFT

This module provides functions to:
1. Load images from file.
2. Convert images to single-channel grayscale.
3. Resize images to target dimensions (e.g. 64x64).
4. Normalize pixel values between [0.0, 1.0] or [0, 255].
5. Generate artificial noise (Additive Gaussian Noise, Salt & Pepper Noise).
6. Save and visualize original and noisy images.
"""

from typing import Tuple, Optional, Union
import os
import numpy as np
import cv2
import matplotlib.pyplot as plt


def load_image(filepath: str) -> np.ndarray:
    """
    Load an image from the given file path.
    
    Args:
        filepath: Path to the image file.
        
    Returns:
        np.ndarray: Loaded image as a NumPy array.
        
    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If the file cannot be decoded as an image.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Image file not found: {filepath}")
    
    # cv2.imread loads in BGR format
    image = cv2.imread(filepath, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Failed to read image at: {filepath}. Check file format.")
    
    # If 3 channels (BGR), convert to RGB for standard representation
    if len(image.shape) == 3 and image.shape[2] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
    return image


def to_grayscale(image: np.ndarray) -> np.ndarray:
    """
    Convert an image to a single-channel 2D grayscale image.
    
    Args:
        image: Input image (2D grayscale or 3D RGB/RGBA).
        
    Returns:
        np.ndarray: 2D array of grayscale pixel intensities.
    """
    if len(image.shape) == 2:
        return image.copy()
    
    if len(image.shape) == 3:
        if image.shape[2] == 4:
            # RGBA to RGB first
            image = cv2.cvtColor(image, cv2.COLOR_RGBA2RGB)
        return cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
    raise ValueError(f"Unsupported image shape for grayscale conversion: {image.shape}")


def resize_image(image: np.ndarray, target_size: Tuple[int, int] = (64, 64),
                 interpolation: int = cv2.INTER_AREA) -> np.ndarray:
    """
    Resize an image to target dimensions (width, height).
    
    Default target is 64x64, which is the foundational scale for our quantum
    patch processing pipeline (64 patches of 8x8 pixels each).
    
    Args:
        image: Input 2D grayscale or 3D color image.
        target_size: Tuple of (height, width) or (width, height). Standard: (64, 64).
        interpolation: OpenCV interpolation method (cv2.INTER_AREA recommended for downsampling).
        
    Returns:
        np.ndarray: Resized image with shape (target_size[0], target_size[1]).
    """
    height, width = target_size
    # cv2.resize takes (width, height)
    resized = cv2.resize(image, (width, height), interpolation=interpolation)
    return resized


def normalize_to_float(image: np.ndarray) -> np.ndarray:
    """
    Normalize pixel values from integer range [0, 255] to float range [0.0, 1.0].
    
    Args:
        image: Input image (typically uint8).
        
    Returns:
        np.ndarray: Float64 array in [0.0, 1.0].
    """
    image_float = image.astype(np.float64)
    # If image is already within [0.0, 1.0], avoid double-dividing
    if image_float.max() > 1.0:
        return image_float / 255.0
    return image_float


def denormalize_to_uint8(image: np.ndarray) -> np.ndarray:
    """
    Denormalize pixel values from float [0.0, 1.0] back to uint8 [0, 255].
    Clips values strictly to [0, 255] before casting.
    
    Args:
        image: Input float image in [0.0, 1.0] or arbitrary float range.
        
    Returns:
        np.ndarray: uint8 image in [0, 255].
    """
    if image.dtype == np.uint8:
        return image.copy()
        
    # If image maximum is <= 1.05, assume it is in [0.0, 1.0]
    if image.max() <= 1.05 and image.min() >= -0.05:
        scaled = image * 255.0
    else:
        scaled = image
        
    clipped = np.clip(scaled, 0.0, 255.0)
    return np.round(clipped).astype(np.uint8)


def add_gaussian_noise(image: np.ndarray,
                       mean: float = 0.0,
                       std: float = 25.0,
                       seed: Optional[int] = None) -> np.ndarray:
    """
    Add Additive White Gaussian Noise (AWGN) to an image.
    
    Handles both uint8 [0, 255] and float [0.0, 1.0] inputs.
    Values are clipped to prevent overflow/underflow.
    
    Args:
        image: Clean input image (uint8 [0, 255] or float [0.0, 1.0]).
        mean: Mean of the Gaussian noise distribution.
        std: Standard deviation of noise (intensity).
             If input is float in [0, 1], std is automatically scaled if given > 1.0.
        seed: Optional random seed for reproducible experiments.
        
    Returns:
        np.ndarray: Noisy image matching the input dtype and range.
    """
    rng = np.random.default_rng(seed)
    is_float = np.issubdtype(image.dtype, np.floating)
    
    if is_float:
        # If image is in [0, 1] and std was specified in [0, 255] scale, convert std
        effective_std = std / 255.0 if std > 1.0 else std
        noise = rng.normal(loc=mean, scale=effective_std, size=image.shape)
        noisy = image + noise
        return np.clip(noisy, 0.0, 1.0)
    else:
        # uint8 mode [0, 255]
        noise = rng.normal(loc=mean, scale=std, size=image.shape)
        noisy = image.astype(np.float64) + noise
        return np.clip(noisy, 0.0, 255.0).astype(np.uint8)


def add_salt_and_pepper_noise(image: np.ndarray,
                              amount: float = 0.05,
                              salt_vs_pepper: float = 0.5,
                              seed: Optional[int] = None) -> np.ndarray:
    """
    Add Salt-and-Pepper (impulse) noise to an image.
    
    Args:
        image: Clean input image.
        amount: Overall proportion of pixels affected (e.g. 0.05 = 5%).
        salt_vs_pepper: Ratio of salt (white) vs pepper (black) noise (0.5 = equal).
        seed: Optional random seed for reproducible experiments.
        
    Returns:
        np.ndarray: Noisy image matching input dtype.
    """
    rng = np.random.default_rng(seed)
    noisy = image.copy()
    is_float = np.issubdtype(image.dtype, np.floating)
    
    salt_val = 1.0 if is_float else 255
    pepper_val = 0.0 if is_float else 0
    
    num_noise = int(np.ceil(amount * image.size))
    
    # Generate random coordinates
    coords = [rng.integers(0, i - 1, int(num_noise)) for i in image.shape]
    
    # Split between salt and pepper
    num_salt = int(np.ceil(num_noise * salt_vs_pepper))
    
    salt_coords = tuple(c[:num_salt] for c in coords)
    pepper_coords = tuple(c[num_salt:] for c in coords)
    
    noisy[salt_coords] = salt_val
    noisy[pepper_coords] = pepper_val
    
    return noisy


def save_image(image: np.ndarray, filepath: str) -> None:
    """
    Save an image to disk. Automatically ensures parent directories exist.
    
    Args:
        image: NumPy array image.
        filepath: Destination file path.
    """
    os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
    
    # If float, convert to uint8 before saving with cv2
    if np.issubdtype(image.dtype, np.floating):
        to_save = denormalize_to_uint8(image)
    else:
        to_save = image
        
    # cv2 expects BGR for 3-channel images
    if len(to_save.shape) == 3 and to_save.shape[2] == 3:
        to_save = cv2.cvtColor(to_save, cv2.COLOR_RGB2BGR)
        
    cv2.imwrite(filepath, to_save)


def denoise_median_3x3(image: np.ndarray) -> np.ndarray:
    """Apply a 3×3 median filter to a grayscale image in [0, 1]."""
    return cv2.medianBlur(np.asarray(image, dtype=np.float32), 3)


def denoise_local_wiener(image: np.ndarray, noise_std: float) -> np.ndarray:
    """Shrink pixel deviations from a 5×5 local mean using Gaussian noise variance."""
    image = np.asarray(image, dtype=np.float64)
    if not np.isfinite(noise_std) or not 0 < noise_std <= 1:
        raise ValueError("Noise standard deviation must be in (0, 1].")
    local_mean = cv2.blur(image, (5, 5))
    local_variance = np.maximum(cv2.blur(image**2, (5, 5)) - local_mean**2, 0)
    noise_variance = noise_std**2
    gain = np.maximum(local_variance - noise_variance, 0) / np.maximum(local_variance, noise_variance)
    return np.clip(local_mean + gain * (image - local_mean), 0, 1)


def remove_isolated_specks(image: np.ndarray) -> tuple[np.ndarray, int]:
    """Replace isolated near-black or near-white outliers in a [0, 1] image."""
    local_median = denoise_median_3x3(image)
    dark = image <= 0.05
    bright = image >= 0.95
    # Count the center as well. Allow at most one neighbor at the same extreme.
    dark_count = cv2.boxFilter(dark.astype(np.uint8), -1, (3, 3),
                               normalize=False, borderType=cv2.BORDER_CONSTANT)
    bright_count = cv2.boxFilter(bright.astype(np.uint8), -1, (3, 3),
                                 normalize=False, borderType=cv2.BORDER_CONSTANT)
    replace = (
        (dark & (dark_count <= 2) & (local_median - image >= 0.15))
        | (bright & (bright_count <= 2) & (image - local_median >= 0.15))
    )
    cleaned = np.where(replace, local_median, image)
    return cleaned, int(np.count_nonzero(replace))


def prepare_image_pipeline(filepath: str,
                           target_size: Tuple[int, int] = (64, 64),
                           noise_type: str = "gaussian",
                           noise_level: float = 25.0,
                           seed: Optional[int] = 42) -> Tuple[np.ndarray, np.ndarray]:
    """
    Convenience function executing the complete Milestone 1 preprocessing pipeline:
    1. Load image
    2. Convert to Grayscale
    3. Resize to target_size (default: 64x64)
    4. Normalize to float [0.0, 1.0]
    5. Generate noisy counterpart
    
    Args:
        filepath: Path to source image.
        target_size: Size for quantum pipeline (default: (64, 64)).
        noise_type: 'gaussian' or 'salt_and_pepper'.
        noise_level: std dev for gaussian (e.g. 25.0), or amount for salt & pepper (e.g. 0.05).
        seed: Random seed for noise reproducibility.
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (clean_image_float, noisy_image_float)
    """
    raw = load_image(filepath)
    gray = to_grayscale(raw)
    resized = resize_image(gray, target_size=target_size)
    clean_float = normalize_to_float(resized)
    
    if noise_type == "gaussian":
        noisy_float = add_gaussian_noise(clean_float, mean=0.0, std=noise_level, seed=seed)
    elif noise_type == "salt_and_pepper":
        noisy_float = add_salt_and_pepper_noise(clean_float, amount=noise_level, seed=seed)
    else:
        raise ValueError(f"Unknown noise type: {noise_type}. Choose 'gaussian' or 'salt_and_pepper'.")
        
    return clean_float, noisy_float


def visualize_comparison(original: np.ndarray,
                         noisy: np.ndarray,
                         title_orig: str = "Original Image",
                         title_noisy: str = "Noisy Image",
                         save_path: Optional[str] = None) -> None:
    """
    Display a side-by-side comparison of original and noisy images,
    along with their intensity histograms.
    
    Args:
        original: Original clean image.
        noisy: Noisy image.
        title_orig: Title for original plot.
        title_noisy: Title for noisy plot.
        save_path: Optional path to save the resulting figure.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    
    # Original Image
    axes[0, 0].imshow(original, cmap='gray', vmin=0, vmax=1 if np.issubdtype(original.dtype, np.floating) else 255)
    axes[0, 0].set_title(f"{title_orig}\nShape: {original.shape}")
    axes[0, 0].axis('off')
    
    # Noisy Image
    axes[0, 1].imshow(noisy, cmap='gray', vmin=0, vmax=1 if np.issubdtype(noisy.dtype, np.floating) else 255)
    axes[0, 1].set_title(f"{title_noisy}\nShape: {noisy.shape}")
    axes[0, 1].axis('off')
    
    # Original Histogram
    axes[1, 0].hist(original.ravel(), bins=50, color='blue', alpha=0.7)
    axes[1, 0].set_title("Original Intensity Distribution")
    axes[1, 0].set_xlabel("Pixel Value")
    axes[1, 0].set_ylabel("Frequency")
    axes[1, 0].grid(True, alpha=0.3)
    
    # Noisy Histogram
    axes[1, 1].hist(noisy.ravel(), bins=50, color='red', alpha=0.7)
    axes[1, 1].set_title("Noisy Intensity Distribution")
    axes[1, 1].set_xlabel("Pixel Value")
    axes[1, 1].set_ylabel("Frequency")
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Comparison plot saved to: {save_path}")
        
    plt.close(fig)
