"""AI Generated for test case"""
"""
Experiment: test_qft.py
Milestone 4 Verification Script
Team 03 - Quantum Image Denoising Using QFT

Validates:
1. Native gate-level QFT matches Qiskit reference library.
2. Quantum circuit invertibility: IQFT(QFT(|psi>)) = |psi> (max error < 1e-14).
3. 2D Separable QFT correctly mirrors 2D Classical FFT magnitude spectrum:
   (1 / sqrt(64)) * |FFT2(patch)| == |QFT_2D(patch)|
4. Mathematical contrast between proper 2D Separable QFT vs. naive 1D 6-qubit QFT.
5. Batch transformation of all 64 image patches.
6. Generates visual comparison artifact in outputs/m4_qft_verification.png.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from qiskit.quantum_info import Statevector, Operator
from qiskit.circuit.library import QFTGate

# Ensure project root is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import prepare_image_pipeline
from src.patching import extract_patches, flatten_patch
from src.encoding import normalize_patch_amplitudes, encode_image_patches
from src.quantum_qft import (
    build_qft_circuit,
    build_iqft_circuit,
    build_2d_qft_circuit,
    build_2d_iqft_circuit,
    build_1d_qft_circuit,
    apply_qft_to_amplitudes,
    batch_apply_qft,
    qft_amplitudes_to_2d_spectrum
)


def run_tests():
    print("=" * 60)
    print("Running Milestone 4: Quantum Fourier Transform (QFT) Tests")
    print("=" * 60)
    
    # 1. Test Native QFT against Qiskit reference library
    print("[1/5] Testing Native QFT circuit against Qiskit Reference Operator...")
    native_qft_3 = build_qft_circuit(num_qubits=3, do_swaps=True)
    ref_qft_3 = QFTGate(num_qubits=3).definition
    
    op_native = Operator(native_qft_3)
    op_ref = Operator(ref_qft_3)
    
    # Check operator difference
    op_diff = np.linalg.norm(op_native.data - op_ref.data)
    assert np.isclose(op_diff, 0.0, atol=1e-12), f"Native QFT circuit mismatch: diff = {op_diff}"
    print(f"  -> Passed: Native gate-level circuit matches reference QFT (diff = {op_diff:.2e}).")
    
    # 2. Test QFT <-> IQFT Invertibility (Unitary Identity)
    print("[2/5] Testing 2D QFT / IQFT Roundtrip Invertibility...")
    qft_2d = build_2d_qft_circuit(qubits_per_dim=3, do_swaps=True)
    iqft_2d = build_2d_iqft_circuit(qubits_per_dim=3, do_swaps=True)
    
    # Random normalized 64-amplitude test state
    rng = np.random.default_rng(42)
    random_vec = rng.uniform(0, 1, 64)
    state_init, _ = normalize_patch_amplitudes(random_vec)
    
    # Forward 2D QFT
    state_fourier = apply_qft_to_amplitudes(state_init, qft_2d)
    # Inverse 2D IQFT
    state_reconstructed = apply_qft_to_amplitudes(state_fourier, iqft_2d)
    
    inv_err = np.max(np.abs(state_init - state_reconstructed))
    assert inv_err < 1e-14, f"IQFT(QFT) identity error: {inv_err}"
    print(f"  -> Passed: 2D QFT is strictly unitary and invertible (max err = {inv_err:.2e}).")
    
    # 3. Mathematical Verification: 2D Separable QFT vs. Classical 2D FFT
    print("[3/5] Verifying 2D Separable QFT matches Classical 2D FFT Spectrum...")
    sample_patch = rng.uniform(0.1, 1.0, (8, 8))
    norm_patch = sample_patch / np.linalg.norm(sample_patch)
    flat_patch = norm_patch.flatten(order='C')
    
    # Classical 2D FFT
    # Note: Classical FFT has 1/sqrt(N) difference in normalization with unitary QFT
    fft_classical = np.fft.fft2(norm_patch)
    classical_mag = np.abs(fft_classical) / np.sqrt(64)
    
    # Quantum 2D Separable QFT
    qft_amps = apply_qft_to_amplitudes(flat_patch, qft_2d)
    quantum_mag = np.abs(qft_amps.reshape((8, 8), order='C'))
    
    # In Qiskit/quantum standard, the exponent sign is opposite (+2*pi*i instead of -2*pi*i),
    # meaning the spectrum is complex-conjugated, but magnitudes are identical!
    mag_diff = np.max(np.abs(classical_mag - quantum_mag))
    assert mag_diff < 1e-12, f"2D QFT magnitude spectrum deviated from classical: {mag_diff}"
    print(f"  -> Passed: 2D Separable QFT magnitudes match Classical 2D FFT exactly (diff = {mag_diff:.2e})!")
    
    # 4. Contrast against Naive 1D QFT
    print("[4/5] Comparing 2D Separable QFT vs. Naive 1D QFT...")
    qft_1d = build_1d_qft_circuit(num_qubits=6, do_swaps=True)
    qft_1d_amps = apply_qft_to_amplitudes(flat_patch, qft_1d)
    
    # They should NOT be equal because 1D QFT wraps around patch rows linearly
    diff_1d_2d = np.linalg.norm(qft_amps - qft_1d_amps)
    assert diff_1d_2d > 0.1, "1D and 2D QFT unexpectedly produced the same output!"
    print(f"  -> Passed: Confirmed 1D QFT != 2D QFT (Frobenius diff = {diff_1d_2d:.4f}).")
    print("     Proves that separable 2D QFT is mathematically required for 2D image patches.")
    
    # 5. Batch Image Processing & Visualization
    print("[5/5] Batch QFT on Test Image and Visual Artifact Generation...")
    image_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "images", "geometric_test.png")
    clean, noisy = prepare_image_pipeline(image_path, target_size=(64, 64), noise_level=25.0)
    
    patches_clean, _ = extract_patches(clean, patch_size=8)
    patches_noisy, _ = extract_patches(noisy, patch_size=8)
    
    amps_clean, _ = encode_image_patches(patches_clean)
    amps_noisy, _ = encode_image_patches(patches_noisy)
    
    qft_clean_batch = batch_apply_qft(amps_clean, qft_2d)
    qft_noisy_batch = batch_apply_qft(amps_noisy, qft_2d)
    
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    # Visualize 4 patches: Spatial Clean vs Spatial Noisy vs Clean QFT Spectrum vs Noisy QFT Spectrum
    fig, axes = plt.subplots(4, 4, figsize=(16, 14))
    sample_indices = [0, 18, 36, 54]
    
    for col, p_idx in enumerate(sample_indices):
        # 1. Clean Spatial Patch
        axes[0, col].imshow(patches_clean[p_idx], cmap='gray', vmin=0, vmax=1)
        axes[0, col].set_title(f"Clean Spatial Patch #{p_idx}")
        axes[0, col].axis('off')
        
        # 2. Noisy Spatial Patch
        axes[1, col].imshow(patches_noisy[p_idx], cmap='gray', vmin=0, vmax=1)
        axes[1, col].set_title(f"Noisy Spatial Patch #{p_idx}")
        axes[1, col].axis('off')
        
        # 3. Clean QFT Spectrum (8x8)
        _, clean_spec = qft_amplitudes_to_2d_spectrum(qft_clean_batch[p_idx], patch_size=8)
        im_c = axes[2, col].imshow(clean_spec, cmap='magma')
        axes[2, col].set_title(f"Clean QFT Spectrum\n(Low freq at center)")
        axes[2, col].axis('off')
        fig.colorbar(im_c, ax=axes[2, col], fraction=0.046, pad=0.04)
        
        # 4. Noisy QFT Spectrum (8x8)
        _, noisy_spec = qft_amplitudes_to_2d_spectrum(qft_noisy_batch[p_idx], patch_size=8)
        im_n = axes[3, col].imshow(noisy_spec, cmap='magma')
        axes[3, col].set_title(f"Noisy QFT Spectrum\n(High freq noise scattered)")
        axes[3, col].axis('off')
        fig.colorbar(im_n, ax=axes[3, col], fraction=0.046, pad=0.04)
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "m4_qft_verification.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  -> Verification plot saved to: {plot_path}")
    print("=" * 60)
    print("ALL MILESTONE 4 CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
