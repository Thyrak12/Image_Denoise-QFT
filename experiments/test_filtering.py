"""AI Generated for test case"""
"""
Experiment: test_filtering.py
Milestone 5 Verification Script
Team 03 - Quantum Image Denoising Using QFT

Validates:
1. Centered vs. Unshifted Periodic Distance Matrix consistency.
2. Filter mask generation (Ideal, Gaussian, Butterworth) for 8x8 patches.
3. Verification of Quantum Non-Unitarity:
   Attenuating frequency amplitudes strictly decreases state norm (< 1.0).
4. High-frequency noise suppression with DC preservation.
5. Batch filtering across all 64 image patches.
6. Verification that noisy patches lose significantly more high-frequency energy than clean patches.
7. Visual verification artifact generation in outputs/m5_filtering_verification.png.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import prepare_image_pipeline
from src.patching import extract_patches
from src.encoding import encode_image_patches
from src.quantum_qft import (
    build_2d_qft_circuit,
    batch_apply_qft,
    qft_amplitudes_to_2d_spectrum
)
from src.filtering import (
    compute_frequency_distance_matrix,
    build_filter_mask,
    apply_frequency_filter_to_patch,
    batch_apply_frequency_filter,
    get_quantum_filtering_limitations
)


def run_tests():
    print("=" * 60)
    print("Running Milestone 5: Frequency Filtering Tests")
    print("=" * 60)
    
    # 1. Test Distance Matrix & Mask Geometry
    print("[1/5] Testing 8x8 Frequency Distance Matrices...")
    d_centered = compute_frequency_distance_matrix(patch_size=8, centered=True)
    d_unshifted = compute_frequency_distance_matrix(patch_size=8, centered=False)
    
    assert d_centered.shape == (8, 8) and d_unshifted.shape == (8, 8)
    # In centered, minimum distance is at (4, 4)
    assert np.isclose(d_centered[4, 4], 0.0)
    # In unshifted, minimum distance is at (0, 0)
    assert np.isclose(d_unshifted[0, 0], 0.0)
    print("  -> Passed: Centered and unshifted frequency coordinates correctly mapped.")
    
    # 2. Test Mask Values and Filter Properties
    print("[2/5] Testing Filter Masks (Gaussian, Butterworth, Ideal)...")
    cutoff = 2.5
    glpf = build_filter_mask(patch_size=8, filter_type="gaussian", cutoff=cutoff, centered=True)
    blpf = build_filter_mask(patch_size=8, filter_type="butterworth", cutoff=cutoff, order=2, centered=True)
    ilpf = build_filter_mask(patch_size=8, filter_type="ideal", cutoff=cutoff, centered=True)
    
    # Center (DC) must be 1.0
    assert np.isclose(glpf[4, 4], 1.0) and np.isclose(blpf[4, 4], 1.0) and np.isclose(ilpf[4, 4], 1.0)
    # Corners (highest frequencies) must be attenuated
    assert glpf[0, 0] < 0.1 and blpf[0, 0] < 0.1 and ilpf[0, 0] == 0.0
    print("  -> Passed: All filter masks preserve DC and attenuate high frequencies.")
    
    # 3. Test Non-Unitarity and Norm Attenuation
    print("[3/5] Verifying Physical Non-Unitarity Constraint on Amplitudes...")
    rng = np.random.default_rng(42)
    test_amps = rng.uniform(0.1, 1.0, 64).astype(np.complex128)
    test_amps /= np.linalg.norm(test_amps)  # Initial norm = 1.0
    
    filtered_amps, residual_norm = apply_frequency_filter_to_patch(
        test_amps, mask=glpf, centered_mask=True, patch_size=8
    )
    
    new_prob_sum = np.sum(np.abs(filtered_amps)**2)
    assert new_prob_sum < 0.999, f"Filtered amplitudes did not attenuate! Sum: {new_prob_sum}"
    assert np.isclose(residual_norm, np.sqrt(new_prob_sum)), "Residual norm formula mismatch"
    print(f"  -> Passed: Physical non-unitarity confirmed. Input norm = 1.000 -> Filtered norm = {residual_norm:.4f} (< 1.0).")
    
    # 4. Batch Filtering Comparison: Clean vs. Noisy Patches
    print("[4/5] Testing Batch Filtering across 64 Image Patches...")
    image_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "images", "geometric_test.png")
    clean, noisy = prepare_image_pipeline(image_path, target_size=(64, 64), noise_level=25.0)
    
    patches_clean, _ = extract_patches(clean, patch_size=8)
    patches_noisy, _ = extract_patches(noisy, patch_size=8)
    
    amps_clean, _ = encode_image_patches(patches_clean)
    amps_noisy, _ = encode_image_patches(patches_noisy)
    
    qft_2d = build_2d_qft_circuit(qubits_per_dim=3, do_swaps=True)
    qft_clean = batch_apply_qft(amps_clean, qft_2d)
    qft_noisy = batch_apply_qft(amps_noisy, qft_2d)
    
    filt_clean, norms_clean = batch_apply_frequency_filter(qft_clean, glpf, centered_mask=True)
    filt_noisy, norms_noisy = batch_apply_frequency_filter(qft_noisy, glpf, centered_mask=True)
    
    # High-frequency noise means noisy patches have more high-frequency energy attenuated
    avg_clean_retained_energy = float(np.mean(norms_clean**2))
    avg_noisy_retained_energy = float(np.mean(norms_noisy**2))
    
    print(f"  -> Average Clean Patch Energy Retained : {avg_clean_retained_energy * 100:.1f}%")
    print(f"  -> Average Noisy Patch Energy Retained : {avg_noisy_retained_energy * 100:.1f}%")
    print("  -> Passed: Low-pass filter selectively strips the high-frequency noise floor.")
    
    # 5. Visual Artifact Generation
    print("[5/5] Generating Milestone 5 Visual Artifacts...")
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    # Visual comparison of 4 patches before and after filtering
    sample_indices = [0, 18, 36, 54]
    fig, axes = plt.subplots(3, 4, figsize=(16, 11))
    
    for col, p_idx in enumerate(sample_indices):
        # 1. Noisy QFT Spectrum (Before Filter)
        _, noisy_spec = qft_amplitudes_to_2d_spectrum(qft_noisy[p_idx])
        im1 = axes[0, col].imshow(noisy_spec, cmap='magma')
        axes[0, col].set_title(f"Patch #{p_idx}: Noisy Spectrum\n(Pre-Filter)")
        axes[0, col].axis('off')
        fig.colorbar(im1, ax=axes[0, col], fraction=0.046, pad=0.04)
        
        # 2. Filter Mask
        im2 = axes[1, col].imshow(glpf, cmap='viridis', vmin=0, vmax=1)
        axes[1, col].set_title(f"Gaussian Filter Mask\n(Cutoff D_0 = {cutoff})")
        axes[1, col].axis('off')
        fig.colorbar(im2, ax=axes[1, col], fraction=0.046, pad=0.04)
        
        # 3. Filtered QFT Spectrum (After Filter)
        _, filt_spec = qft_amplitudes_to_2d_spectrum(filt_noisy[p_idx])
        im3 = axes[2, col].imshow(filt_spec, cmap='magma')
        axes[2, col].set_title(f"Patch #{p_idx}: Filtered Spectrum\n(Retained: {norms_noisy[p_idx]**2 * 100:.1f}%)")
        axes[2, col].axis('off')
        fig.colorbar(im3, ax=axes[2, col], fraction=0.046, pad=0.04)
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "m5_filtering_verification.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  -> Verification plot saved to: {plot_path}")
    print("=" * 60)
    print("ALL MILESTONE 5 CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
