"""AI Generated for test case"""

"""
Experiment: test_classical_fft.py
Milestone 2 Verification Script
Team 03 - Quantum Image Denoising Using QFT

Validates:
1. Perfect reconstruction of 2D FFT and IFFT (Identity check).
2. Generation of Ideal, Gaussian, and Butterworth low-pass filter masks.
3. Frequency domain filtering and image denoising.
4. Quantitative metrics evaluation (MSE, PSNR, SSIM improvement).
5. Saving full pipeline visualization to outputs/m2_classical_fft_verification.png.
"""

import os
import sys
import numpy as np

# Ensure project root is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import prepare_image_pipeline
from src.classical_fft import (
    compute_fft2,
    shift_fft,
    unshift_fft,
    compute_magnitude_spectrum,
    create_ideal_lowpass_filter,
    create_gaussian_lowpass_filter,
    create_butterworth_lowpass_filter,
    apply_filter,
    compute_ifft2,
    denoise_patch_fft,
    visualize_fft_pipeline
)
from src.evaluation import evaluate_all


def run_tests():
    print("=" * 60)
    print("Running Milestone 2: Classical FFT Baseline Tests")
    print("=" * 60)
    
    # 1. Test FFT -> IFFT roundtrip identity
    print("[1/5] Testing 2D FFT / IFFT roundtrip identity...")
    sample_img = np.random.default_rng(42).uniform(0, 1, (8, 8))
    f_shift = shift_fft(compute_fft2(sample_img))
    reconstructed = compute_ifft2(f_shift)
    max_diff = np.max(np.abs(sample_img - reconstructed))
    assert max_diff < 1e-10, f"Roundtrip identity error: max diff = {max_diff}"
    print(f"  -> Passed: FFT -> IFFT is mathematically invertible (max err = {max_diff:.2e}).")
    
    # 2. Test filter mask properties
    print("[2/5] Testing filter masks (Ideal, Gaussian, Butterworth)...")
    shape = (8, 8)
    ilpf = create_ideal_lowpass_filter(shape, cutoff=2)
    glpf = create_gaussian_lowpass_filter(shape, cutoff=2)
    blpf = create_butterworth_lowpass_filter(shape, cutoff=2, order=2)
    
    # Check center value is 1.0 (DC component pass)
    cr, cc = shape[0] // 2, shape[1] // 2
    assert np.isclose(ilpf[cr, cc], 1.0) and np.isclose(glpf[cr, cc], 1.0) and np.isclose(blpf[cr, cc], 1.0)
    # Check corners are attenuated (high frequency cutoff)
    assert glpf[0, 0] < 0.1 and blpf[0, 0] < 0.1
    print("  -> Passed: All filter masks correctly preserve DC center and attenuate corners.")
    
    # 3. Load dataset image and prepare noisy input
    print("[3/5] Loading test image and adding Gaussian noise...")
    image_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "images", "geometric_test.png")
    clean, noisy = prepare_image_pipeline(image_path, target_size=(64, 64), noise_level=25.0, seed=42)
    
    metrics_noisy = evaluate_all(clean, noisy)
    print(f"  -> Noisy Image Metrics: PSNR={metrics_noisy['PSNR']:.2f} dB, SSIM={metrics_noisy['SSIM']:.4f}, MSE={metrics_noisy['MSE']:.5f}")
    
    # 4. Run Classical FFT Denoising
    print("[4/5] Running Classical FFT Low-Pass Denoising (Gaussian, Cutoff=2.5)...")
    denoised = denoise_patch_fft(noisy, "gaussian", 2.5)
    spectrum = shift_fft(compute_fft2(noisy[32:40, 48:56]))
    mask = create_gaussian_lowpass_filter((8, 8), cutoff=2.5)
    noisy_spec = compute_magnitude_spectrum(spectrum)
    filt_spec = compute_magnitude_spectrum(spectrum * mask)
    
    metrics_denoised = evaluate_all(clean, denoised)
    print(f"  -> Denoised Metrics   : PSNR={metrics_denoised['PSNR']:.2f} dB, SSIM={metrics_denoised['SSIM']:.4f}, MSE={metrics_denoised['MSE']:.5f}")
    
    psnr_gain = metrics_denoised['PSNR'] - metrics_noisy['PSNR']
    mse_reduction = (metrics_noisy['MSE'] - metrics_denoised['MSE']) / metrics_noisy['MSE'] * 100.0
    print(f"  -> Metric Improvement : PSNR +{psnr_gain:.2f} dB | MSE Reduced by {mse_reduction:.1f}%")
    assert metrics_denoised['MSE'] < metrics_noisy['MSE'], "Denoised image MSE should be lower than noisy image!"
    print("  -> Passed: Classical FFT denoising successfully improved image metrics.")
    
    # 5. Save visual artifacts
    print("[5/5] Generating Milestone 2 visual verification artifacts...")
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    plot_path = os.path.join(output_dir, "m2_classical_fft_verification.png")
    visualize_fft_pipeline(
        clean=clean,
        noisy=noisy,
        denoised=denoised,
        noisy_spectrum=noisy_spec,
        filtered_spectrum=filt_spec,
        filter_mask=mask,
        save_path=plot_path
    )
    print(f"  -> Verification plot saved to: {plot_path}")
    print("=" * 60)
    print("ALL MILESTONE 2 CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
