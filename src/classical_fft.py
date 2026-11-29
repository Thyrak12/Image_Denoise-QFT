"""
Module: classical_fft.py
Milestone 2 — Classical Fourier Transform Baseline
Team 03 - Quantum Image Denoising Using QFT

This module provides the traditional 2D Fourier-based image denoising pipeline:
1. 2D Fast Fourier Transform (FFT) and centering (fftshift).
2. Log-magnitude spectrum computation for visualization.
3. Frequency low-pass filters:
   - Ideal Low-Pass Filter (ILPF)
   - Gaussian Low-Pass Filter (GLPF)
   - Butterworth Low-Pass Filter (BLPF)
4. Mask application in frequency domain.
5. Inverse 2D FFT (IFFT) and real-space image reconstruction.
6. Comprehensive visualization of spatial and frequency domains.
"""

from typing import Tuple, Optional, Union
import os
import numpy as np
import matplotlib.pyplot as plt

from .filtering import build_patch_filter_masks
from .patching import extract_patches, reconstruct_from_patches


def denoise_patch_fft(image, filter_type, cutoff, *, stride=8, noise_std=None):
    """Denoise with the same patch layout and masks as the QFT simulation."""
    patches, grid = extract_patches(image, stride=stride)
    masks = build_patch_filter_masks(patches, filter_type, cutoff, noise_std=noise_std)
    spatial = np.fft.ifft2(np.fft.fft2(patches) * masks).real
    return np.clip(reconstruct_from_patches(spatial, grid, stride=stride), 0, 1)


def compute_fft2(image: np.ndarray) -> np.ndarray:
    """
    Compute the 2D Discrete Fourier Transform using Fast Fourier Transform (FFT).
    
    Args:
        image: 2D array of grayscale pixel values.
        
    Returns:
        np.ndarray: Complex 2D array representing frequency components F(u, v).
    """
    if len(image.shape) != 2:
        raise ValueError(f"Expected 2D grayscale image, got shape: {image.shape}")
    return np.fft.fft2(image.astype(np.float64))


def shift_fft(f_transform: np.ndarray) -> np.ndarray:
    """
    Shift the zero-frequency (DC component) to the center of the spectrum.
    
    By default, np.fft.fft2 places (u=0, v=0) at the top-left corner.
    fftshift rearranges the quadrants so (0, 0) is at (M/2, N/2).
    
    Args:
        f_transform: 2D complex Fourier transform.
        
    Returns:
        np.ndarray: Shifted 2D complex Fourier transform.
    """
    return np.fft.fftshift(f_transform)


def unshift_fft(f_shifted: np.ndarray) -> np.ndarray:
    """
    Inverse shift to move zero-frequency component back to top-left corner
    prior to calling inverse FFT.
    
    Args:
        f_shifted: Centered 2D complex Fourier transform.
        
    Returns:
        np.ndarray: Unshifted 2D complex Fourier transform.
    """
    return np.fft.ifftshift(f_shifted)


def compute_magnitude_spectrum(f_shifted: np.ndarray) -> np.ndarray:
    """
    Compute log-magnitude spectrum for human-interpretable visualization:
    S(u, v) = log(1 + |F_shift(u, v)|)
    
    The dynamic range of raw Fourier coefficients can span many orders of
    magnitude; logarithmic compression allows both DC and high frequencies
    to be viewed simultaneously.
    
    Args:
        f_shifted: Centered 2D complex Fourier transform.
        
    Returns:
        np.ndarray: Real 2D array of log-magnitude values.
    """
    magnitude = np.abs(f_shifted)
    return np.log1p(magnitude)  # log(1 + magnitude) avoids log(0)


def _get_distance_matrix(shape: Tuple[int, int]) -> np.ndarray:
    """
    Helper function to compute Euclidean distance of each frequency coordinate (u, v)
    from the spectrum center (M/2, N/2):
    D(u, v) = sqrt((u - M/2)^2 + (v - N/2)^2)
    """
    rows, cols = shape
    center_r, center_c = rows / 2.0, cols / 2.0
    u = np.arange(rows) - center_r
    v = np.arange(cols) - center_c
    uu, vv = np.meshgrid(u, v, indexing='ij')
    return np.sqrt(uu**2 + vv**2)


def create_ideal_lowpass_filter(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    """
    Create an Ideal Low-Pass Filter (ILPF) mask:
    H(u, v) = 1 if D(u, v) <= D_0 else 0
    
    Note: Ideal cutoffs introduce ringing artifacts (Gibbs phenomenon) in spatial domain
    due to sharp step discontinuity in the frequency domain.
    
    Args:
        shape: Dimensions (height, width) of the image/spectrum.
        cutoff: Cutoff radius D_0 in pixels from center.
        
    Returns:
        np.ndarray: 2D binary float array in [0.0, 1.0].
    """
    dist = _get_distance_matrix(shape)
    mask = (dist <= cutoff).astype(np.float64)
    return mask


def create_gaussian_lowpass_filter(shape: Tuple[int, int], cutoff: float) -> np.ndarray:
    """
    Create a Gaussian Low-Pass Filter (GLPF) mask:
    H(u, v) = exp(-D(u, v)^2 / (2 * D_0^2))
    
    Smooth transition with zero ringing artifacts (the Fourier transform of a
    Gaussian is also a Gaussian).
    
    Args:
        shape: Dimensions (height, width) of the image/spectrum.
        cutoff: Cutoff radius D_0 (spread standard deviation).
        
    Returns:
        np.ndarray: 2D float array in [0.0, 1.0].
    """
    if cutoff <= 0:
        raise ValueError("Cutoff frequency must be positive.")
    dist = _get_distance_matrix(shape)
    mask = np.exp(-(dist**2) / (2.0 * (cutoff**2)))
    return mask


def create_butterworth_lowpass_filter(shape: Tuple[int, int], cutoff: float, order: int = 2) -> np.ndarray:
    """
    Create a Butterworth Low-Pass Filter (BLPF) of order n:
    H(u, v) = 1 / (1 + [D(u, v) / D_0]^(2n))
    
    Balances sharp transition with minimal ringing artifacts.
    
    Args:
        shape: Dimensions (height, width) of the image/spectrum.
        cutoff: Cutoff radius D_0.
        order: Filter order n (typically 1 to 4).
        
    Returns:
        np.ndarray: 2D float array in [0.0, 1.0].
    """
    if cutoff <= 0:
        raise ValueError("Cutoff frequency must be positive.")
    dist = _get_distance_matrix(shape)
    # Avoid zero division if D_0 is small
    mask = 1.0 / (1.0 + (dist / cutoff)**(2 * order))
    return mask


def apply_filter(f_shifted: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """
    Apply frequency filter mask to centered Fourier transform:
    G(u, v) = F_shifted(u, v) * H(u, v)
    
    Args:
        f_shifted: Centered 2D complex Fourier transform.
        mask: 2D real filter mask matching spectrum shape.
        
    Returns:
        np.ndarray: Filtered centered complex spectrum.
    """
    if f_shifted.shape != mask.shape:
        raise ValueError(f"Shape mismatch: spectrum {f_shifted.shape} vs mask {mask.shape}")
    return f_shifted * mask


def compute_ifft2(f_filtered_shifted: np.ndarray) -> np.ndarray:
    """
    Perform Inverse 2D FFT on centered filtered spectrum and reconstruct
    spatial domain image:
    f_reconstructed(x, y) = Re(IFFT2(ifftshift(G(u, v))))
    
    Args:
        f_filtered_shifted: Centered filtered 2D complex spectrum.
        
    Returns:
        np.ndarray: Real 2D spatial image.
    """
    # 1. Unshift the spectrum
    f_unshifted = unshift_fft(f_filtered_shifted)
    
    # 2. Compute 2D Inverse FFT
    reconstructed_complex = np.fft.ifft2(f_unshifted)
    
    # 3. Take the real part (imaginary residuals are numerical round-off errors)
    reconstructed_real = np.real(reconstructed_complex)
    
    return reconstructed_real


def denoise_image_fft(image: np.ndarray,
                      filter_type: str = "gaussian",
                      cutoff: float = 16.0,
                      order: int = 2) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Complete Classical 2D FFT Denoising Pipeline:
    image -> FFT2 -> fftshift -> Filter Mask -> ifftshift -> IFFT2 -> real -> clip
    
    Args:
        image: 2D grayscale image (float in [0.0, 1.0]).
        filter_type: 'gaussian', 'butterworth', or 'ideal'.
        cutoff: Cutoff frequency radius D_0.
        order: Order for Butterworth filter.
        
    Returns:
        Tuple:
            - denoised_image (np.ndarray): Filtered spatial image clipped to [0.0, 1.0].
            - original_spectrum_mag (np.ndarray): Log-magnitude of input image spectrum.
            - filtered_spectrum_mag (np.ndarray): Log-magnitude of filtered spectrum.
            - filter_mask (np.ndarray): The 2D frequency filter mask H(u, v).
    """
    # 1. Forward FFT and shift
    f_transform = compute_fft2(image)
    f_shift = shift_fft(f_transform)
    orig_spectrum_mag = compute_magnitude_spectrum(f_shift)
    
    # 2. Generate filter mask
    shape = image.shape
    if filter_type.lower() == "gaussian":
        mask = create_gaussian_lowpass_filter(shape, cutoff=cutoff)
    elif filter_type.lower() == "butterworth":
        mask = create_butterworth_lowpass_filter(shape, cutoff=cutoff, order=order)
    elif filter_type.lower() == "ideal":
        mask = create_ideal_lowpass_filter(shape, cutoff=cutoff)
    else:
        raise ValueError(f"Unknown filter type '{filter_type}'. Choose 'gaussian', 'butterworth', or 'ideal'.")
        
    # 3. Frequency domain filtering
    f_shift_filtered = apply_filter(f_shift, mask)
    filtered_spectrum_mag = compute_magnitude_spectrum(f_shift_filtered)
    
    # 4. Inverse FFT reconstruction
    reconstructed = compute_ifft2(f_shift_filtered)
    
    # 5. Clip to valid image range [0.0, 1.0]
    denoised_image = np.clip(reconstructed, 0.0, 1.0)
    
    return denoised_image, orig_spectrum_mag, filtered_spectrum_mag, mask


def visualize_fft_pipeline(clean: np.ndarray,
                           noisy: np.ndarray,
                           denoised: np.ndarray,
                           noisy_spectrum: np.ndarray,
                           filtered_spectrum: np.ndarray,
                           filter_mask: np.ndarray,
                           save_path: Optional[str] = None) -> None:
    """
    Visualizes the entire classical FFT denoising pipeline in a 2x3 grid:
    Top row: Clean Image | Noisy Image | Denoised Image
    Bottom row: Noisy Spectrum | Filter Mask H(u, v) | Filtered Spectrum
    """
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    
    # Top Row: Spatial Domain
    axes[0, 0].imshow(clean, cmap='gray', vmin=0, vmax=1)
    axes[0, 0].set_title(f"Clean Ground Truth\n({clean.shape[0]}x{clean.shape[1]})", fontsize=12)
    axes[0, 0].axis('off')
    
    axes[0, 1].imshow(noisy, cmap='gray', vmin=0, vmax=1)
    axes[0, 1].set_title("Noisy Input Image\n(Additive Gaussian)", fontsize=12)
    axes[0, 1].axis('off')
    
    axes[0, 2].imshow(denoised, cmap='gray', vmin=0, vmax=1)
    axes[0, 2].set_title("Classical FFT Denoised\n(Low-Pass Filtered)", fontsize=12)
    axes[0, 2].axis('off')
    
    # Bottom Row: Frequency Domain
    im_spec = axes[1, 0].imshow(noisy_spectrum, cmap='magma')
    axes[1, 0].set_title("Noisy Log-Magnitude Spectrum\nlog(1 + |F(u, v)|)", fontsize=12)
    axes[1, 0].axis('off')
    fig.colorbar(im_spec, ax=axes[1, 0], fraction=0.046, pad=0.04)
    
    im_mask = axes[1, 1].imshow(filter_mask, cmap='viridis', vmin=0, vmax=1)
    axes[1, 1].set_title("Low-Pass Filter Mask H(u, v)\n(Frequency Passband)", fontsize=12)
    axes[1, 1].axis('off')
    fig.colorbar(im_mask, ax=axes[1, 1], fraction=0.046, pad=0.04)
    
    im_filt_spec = axes[1, 2].imshow(filtered_spectrum, cmap='magma')
    axes[1, 2].set_title("Filtered Spectrum\nlog(1 + |G(u, v)|)", fontsize=12)
    axes[1, 2].axis('off')
    fig.colorbar(im_filt_spec, ax=axes[1, 2], fraction=0.046, pad=0.04)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Classical FFT pipeline visualization saved to: {save_path}")
        
    plt.close(fig)
