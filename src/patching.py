""" Image Patching and Reassembly

This module provides functions to:
1. Divide an image (e.g. 64x64) into non-overlapping small square patches (e.g. 8x8).
2. Flatten patches into 1D vectors (64 elements) for quantum encoding.
3. Reshape 1D vectors back into 2D square patches.
4. Reconstruct the full 2D image from an array of patches.
5. Validate exact roundtrip reconstruction identity. """

from typing import Tuple, List
import numpy as np


def extract_patches(image: np.ndarray, patch_size: int = 8) -> Tuple[np.ndarray, Tuple[int, int]]:
    """ Subdivide a 2D image into fixed square patches. """
    if len(image.shape) != 2:
        raise ValueError(f"Expected 2D image, got shape: {image.shape}")
        
    height, width = image.shape
    if patch_size <= 0:
        raise ValueError("Patch size must be positive.")
    if min(height, width) < patch_size or height % patch_size or width % patch_size:
        raise ValueError(
            f"Image dimensions ({height}, {width}) cannot be covered exactly "
            f"with patch size {patch_size}."
        )
        
    num_rows = height // patch_size
    num_cols = width // patch_size
    num_patches = num_rows * num_cols
    
    patches = np.zeros((num_patches, patch_size, patch_size), dtype=image.dtype)
    
    idx = 0
    for r in range(num_rows):
        for c in range(num_cols):
            r_start = r * patch_size
            r_end = r_start + patch_size
            c_start = c * patch_size
            c_end = c_start + patch_size
            patches[idx] = image[r_start:r_end, c_start:c_end]
            idx += 1
            
    return patches, (num_rows, num_cols)


def reconstruct_from_patches(patches: np.ndarray, grid_shape: Tuple[int, int], patch_size: int = 8) -> np.ndarray:
    """ Reassemble an array of patches back into the full 2D spatial image. """
    num_rows, num_cols = grid_shape
    expected_patches = num_rows * num_cols
    
    if len(patches) != expected_patches:
        raise ValueError(
            f"Expected {expected_patches} patches for grid {grid_shape}, but got {len(patches)}."
        )
        
    if patch_size <= 0:
        raise ValueError("Patch size must be positive.")
    reconstructed = np.zeros((num_rows * patch_size, num_cols * patch_size), dtype=patches.dtype)
    
    idx = 0
    for r in range(num_rows):
        for c in range(num_cols):
            r_start = r * patch_size
            r_end = r_start + patch_size
            c_start = c * patch_size
            c_end = c_start + patch_size
            reconstructed[r_start:r_end, c_start:c_end] = patches[idx]
            idx += 1
            
    return reconstructed


def flatten_patch(patch: np.ndarray) -> np.ndarray:
    """ Flatten an (8x8) 2D patch into a 64-element 1D vector using row-major order. """
    return patch.flatten(order='C')


def unflatten_patch(vector: np.ndarray, patch_size: int = 8) -> np.ndarray:
    """ Reshape a 64-element 1D vector back into an (8x8) 2D patch. """
    expected_len = patch_size * patch_size
    if len(vector) != expected_len:
        raise ValueError(f"Expected vector of length {expected_len}, got {len(vector)}.")
    return vector.reshape((patch_size, patch_size), order='C')
