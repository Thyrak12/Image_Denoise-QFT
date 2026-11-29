"""
Module: patching.py
Milestone 3 — Image Patching and Reassembly
Team 03 - Quantum Image Denoising Using QFT

This module provides functions to:
1. Divide an image (e.g. 64x64) into non-overlapping small square patches (e.g. 8x8).
2. Flatten patches into 1D vectors (64 elements) for quantum encoding.
3. Reshape 1D vectors back into 2D square patches.
4. Reconstruct the full 2D image from an array of patches.
5. Validate exact roundtrip reconstruction identity.
"""

from typing import Tuple, List
import numpy as np


def extract_patches(image: np.ndarray, patch_size: int = 8, *,
                    stride: int | None = None) -> Tuple[np.ndarray, Tuple[int, int]]:
    """
    Subdivide a 2D image into square patches, with optional overlap.
    
    For a 64x64 image with patch_size=8:
    - Grid dimensions: (64 // 8, 64 // 8) = (8, 8)
    - Total patches: 8 * 8 = 64 patches.
    - Each patch has 8 * 8 = 64 pixels.
    
    Args:
        image: 2D array of grayscale pixel values.
        patch_size: Width and height of each square patch (default: 8).
        stride: Patch step in pixels (default: patch_size for non-overlapping tiles).
        
    Returns:
        Tuple[np.ndarray, Tuple[int, int]]:
            - patches: Array of shape (num_patches, patch_size, patch_size).
            - grid_shape: (num_patch_rows, num_patch_cols).
            
    Raises:
        ValueError: If the chosen grid cannot cover the image exactly.
    """
    if len(image.shape) != 2:
        raise ValueError(f"Expected 2D image, got shape: {image.shape}")
        
    height, width = image.shape
    stride = patch_size if stride is None else stride
    if not 0 < stride <= patch_size:
        raise ValueError("Stride must be positive and no larger than the patch size.")
    if (
        min(height, width) < patch_size
        or (height - patch_size) % stride
        or (width - patch_size) % stride
    ):
        raise ValueError(
            f"Image dimensions ({height}, {width}) cannot be covered exactly "
            f"with patch size {patch_size} and stride {stride}."
        )
        
    num_rows = 1 + (height - patch_size) // stride
    num_cols = 1 + (width - patch_size) // stride
    num_patches = num_rows * num_cols
    
    patches = np.zeros((num_patches, patch_size, patch_size), dtype=image.dtype)
    
    idx = 0
    for r in range(num_rows):
        for c in range(num_cols):
            r_start = r * stride
            r_end = r_start + patch_size
            c_start = c * stride
            c_end = c_start + patch_size
            patches[idx] = image[r_start:r_end, c_start:c_end]
            idx += 1
            
    return patches, (num_rows, num_cols)


def reconstruct_from_patches(patches: np.ndarray,
                             grid_shape: Tuple[int, int],
                             patch_size: int = 8, *,
                             stride: int | None = None) -> np.ndarray:
    """
    Reassemble an array of patches back into the full 2D spatial image.
    
    Args:
        patches: Array of shape (num_patches, patch_size, patch_size).
        grid_shape: Tuple (num_patch_rows, num_patch_cols).
        patch_size: Width and height of each square patch (default: 8).
        stride: Patch step used during extraction. Overlaps are blended with
            a tapered window and normalized by the sum of weights per pixel.
        
    Returns:
        np.ndarray: Reconstructed full 2D image.
    """
    num_rows, num_cols = grid_shape
    expected_patches = num_rows * num_cols
    
    if len(patches) != expected_patches:
        raise ValueError(
            f"Expected {expected_patches} patches for grid {grid_shape}, but got {len(patches)}."
        )
        
    stride = patch_size if stride is None else stride
    if not 0 < stride <= patch_size:
        raise ValueError("Stride must be positive and no larger than the patch size.")
    height = (num_rows - 1) * stride + patch_size
    width = (num_cols - 1) * stride + patch_size
    overlap = stride < patch_size
    dtype = np.result_type(patches.dtype, np.float64) if overlap else patches.dtype
    reconstructed = np.zeros((height, width), dtype=dtype)
    if overlap:
        # Exclude the zero endpoints so outer image pixels are covered too.
        taper = np.hanning(patch_size + 2)[1:-1]
        window = np.outer(taper, taper)
        weights = np.zeros((height, width))
    
    idx = 0
    for r in range(num_rows):
        for c in range(num_cols):
            r_start = r * stride
            r_end = r_start + patch_size
            c_start = c * stride
            c_end = c_start + patch_size
            region = np.s_[r_start:r_end, c_start:c_end]
            if overlap:
                reconstructed[region] += patches[idx] * window
                weights[region] += window
            else:
                reconstructed[region] = patches[idx]
            idx += 1
            
    return reconstructed / weights if overlap else reconstructed


def flatten_patch(patch: np.ndarray) -> np.ndarray:
    """
    Flatten an (8x8) 2D patch into a 64-element 1D vector using row-major order.
    
    Note on 2D Quantum Mapping:
    Under row-major ordering, pixel (r, c) maps to index i = 8*r + c.
    In binary: i = (r2 r1 r0 c2 c1 c0)_2.
    The first 3 qubits encode the row, and the second 3 qubits encode the column.
    
    Args:
        patch: 2D array of shape (patch_size, patch_size).
        
    Returns:
        np.ndarray: 1D array of shape (patch_size * patch_size,).
    """
    return patch.flatten(order='C')


def unflatten_patch(vector: np.ndarray, patch_size: int = 8) -> np.ndarray:
    """
    Reshape a 64-element 1D vector back into an (8x8) 2D patch.
    
    Args:
        vector: 1D array of length patch_size * patch_size.
        patch_size: Patch dimension (default: 8).
        
    Returns:
        np.ndarray: 2D array of shape (patch_size, patch_size).
    """
    expected_len = patch_size * patch_size
    if len(vector) != expected_len:
        raise ValueError(f"Expected vector of length {expected_len}, got {len(vector)}.")
    return vector.reshape((patch_size, patch_size), order='C')
