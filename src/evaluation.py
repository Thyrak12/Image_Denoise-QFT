"""
Module: evaluation.py
Milestone 7 / Benchmark Utilities
Team 03 - Quantum Image Denoising Using QFT

Computes objective image quality metrics:
1. MSE  (Mean Squared Error)
2. PSNR (Peak Signal-to-Noise Ratio)
3. SSIM (Structural Similarity Index Measure)
"""

from typing import Dict
import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compute_skimage_psnr
from skimage.metrics import structural_similarity as compute_skimage_ssim


def calculate_mse(image_true: np.ndarray, image_test: np.ndarray) -> float:
    """
    Compute Mean Squared Error (MSE) between two images:
    MSE = (1 / (M * N)) * sum((I_true - I_test)^2)
    
    Lower is better (0.0 means identical images).
    """
    return float(np.mean((image_true.astype(np.float64) - image_test.astype(np.float64)) ** 2))


def calculate_psnr(image_true: np.ndarray, image_test: np.ndarray, data_range: float = 1.0) -> float:
    """
    Compute Peak Signal-to-Noise Ratio (PSNR) in decibels (dB):
    PSNR = 10 * log10(MAX_I^2 / MSE)
    
    Higher is better.
    """
    return float(compute_skimage_psnr(image_true, image_test, data_range=data_range))


def calculate_ssim(image_true: np.ndarray, image_test: np.ndarray, data_range: float = 1.0) -> float:
    """
    Compute Structural Similarity Index Measure (SSIM) in [-1.0, 1.0]:
    Compares luminance, contrast, and structure.
    
    Higher is better (1.0 means identical structure).
    """
    return float(compute_skimage_ssim(image_true, image_test, data_range=data_range))


def evaluate_all(image_true: np.ndarray, image_test: np.ndarray, data_range: float = 1.0) -> Dict[str, float]:
    """
    Compute all three primary evaluation metrics in one call.
    
    Returns:
        Dict with keys: 'MSE', 'PSNR', 'SSIM'
    """
    return {
        "MSE": calculate_mse(image_true, image_test),
        "PSNR": calculate_psnr(image_true, image_test, data_range=data_range),
        "SSIM": calculate_ssim(image_true, image_test, data_range=data_range)
    }
