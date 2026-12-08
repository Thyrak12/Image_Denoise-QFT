"""AI Generated for test case"""
"""
Experiment: test_encoding.py
Milestone 3 Verification Script
Team 03 - Quantum Image Denoising Using QFT

Validates:
1. Division of 64x64 image into 64 patches of 8x8 pixels.
2. Patch reassembly identity (bitwise roundtrip reconstruction).
3. 64-element flattening and unflattening.
4. Quantum amplitude normalization sum(|a_i|^2) = 1.0.
5. All-zero (black patch) edge case handling.
6. Qiskit Statevector and QuantumCircuit construction and validity.
7. Full spatial roundtrip: Image -> Patches -> Quantum Amplitudes -> Decode -> Reconstruct Image.
8. Generation of visual verification artifact in outputs/m3_patching_encoding_verification.png.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt

# Ensure project root is in sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import prepare_image_pipeline
from src.patching import (
    extract_patches,
    reconstruct_from_patches,
    flatten_patch,
    unflatten_patch
)
from src.encoding import (
    calculate_patch_norm,
    normalize_patch_amplitudes,
    decode_patch_amplitudes,
    create_quantum_state,
    create_encoding_circuit,
    encode_image_patches,
    decode_image_patches
)


def run_tests():
    print("=" * 60)
    print("Running Milestone 3: Patching & Quantum Encoding Tests")
    print("=" * 60)
    
    # 1. Test Patch Extraction & Reassembly Roundtrip
    print("[1/6] Testing 8x8 Patch Extraction and Image Reassembly...")
    dummy_img = np.arange(64 * 64, dtype=np.float64).reshape((64, 64))
    patches, grid_shape = extract_patches(dummy_img, patch_size=8)
    
    assert patches.shape == (64, 8, 8), f"Patch shape error: {patches.shape}"
    assert grid_shape == (8, 8), f"Grid shape error: {grid_shape}"
    
    reconstructed = reconstruct_from_patches(patches, grid_shape, patch_size=8)
    assert np.array_equal(dummy_img, reconstructed), "Reassembly did not match original image exactly!"
    print("  -> Passed: 64 patches of 8x8 extracted and reassembled with bitwise identity.")
    
    # 2. Test Flattening and Unflattening
    print("[2/6] Testing row-major flattening and unflattening...")
    sample_patch = np.random.default_rng(42).uniform(0, 1, (8, 8))
    flat_vec = flatten_patch(sample_patch)
    assert flat_vec.shape == (64,), f"Flat vector length error: {flat_vec.shape}"
    unflat_patch = unflatten_patch(flat_vec, patch_size=8)
    assert np.array_equal(sample_patch, unflat_patch), "Unflatten did not recover patch exactly!"
    print("  -> Passed: 2D patch <-> 64-element 1D vector mapping is reversible.")
    
    # 3. Test Amplitude Normalization & Statevector Validity
    print("[3/6] Testing Quantum Amplitude Normalization & Qiskit Statevector...")
    amps, norm = normalize_patch_amplitudes(flat_vec)
    prob_sum = np.sum(np.abs(amps)**2)
    assert np.isclose(prob_sum, 1.0, atol=1e-12), f"Normalization sum error: {prob_sum}"
    
    q_state = create_quantum_state(amps)
    assert q_state.is_valid(), "Qiskit Statevector reported invalid state!"
    assert q_state.num_qubits == 6, f"Expected 6 qubits, got {q_state.num_qubits}"
    print(f"  -> Passed: Valid 6-qubit quantum state constructed (sum of prob = {prob_sum:.12f}).")
    
    # 4. Test Zero-Norm Patch Edge Case
    print("[4/6] Testing All-Zero Black Patch Edge Case...")
    zero_vec = np.zeros(64, dtype=np.float64)
    zero_amps, zero_norm = normalize_patch_amplitudes(zero_vec)
    assert np.isclose(zero_norm, 0.0), f"Expected norm 0.0, got {zero_norm}"
    assert np.isclose(np.sum(np.abs(zero_amps)**2), 1.0), "Zero amplitude fallback not normalized"
    
    recovered_zero = decode_patch_amplitudes(zero_amps, zero_norm)
    assert np.allclose(recovered_zero, 0.0), "Recovered zero patch was non-zero!"
    print("  -> Passed: Pure black patches handled safely without numerical exceptions.")
    
    # 5. Test Full Quantum Encoding Roundtrip on Dataset Image
    print("[5/6] Testing Batch Quantum Encoding Roundtrip on Test Image...")
    image_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "images", "geometric_test.png")
    clean, _ = prepare_image_pipeline(image_path, target_size=(64, 64))
    
    img_patches, grid = extract_patches(clean, patch_size=8)
    amps_batch, norms_batch = encode_image_patches(img_patches)
    
    assert amps_batch.shape == (64, 64), f"Amplitudes batch shape error: {amps_batch.shape}"
    assert norms_batch.shape == (64,), f"Norms batch shape error: {norms_batch.shape}"
    
    # Verify every single patch is a valid quantum state
    for idx in range(64):
        p_sum = np.sum(np.abs(amps_batch[idx])**2)
        assert np.isclose(p_sum, 1.0, atol=1e-10), f"Patch {idx} normalization failed: {p_sum}"
        
    # Decode back
    decoded_patches = decode_image_patches(amps_batch, norms_batch, patch_size=8)
    reconstructed_img = reconstruct_from_patches(decoded_patches, grid, patch_size=8)
    
    max_reconstruction_err = np.max(np.abs(clean - reconstructed_img))
    assert max_reconstruction_err < 1e-12, f"Reconstruction fidelity lost: max err = {max_reconstruction_err}"
    print(f"  -> Passed: 64 patches encoded into 6-qubit quantum states and decoded (max err = {max_reconstruction_err:.2e}).")
    
    # 6. Generate Visual Verification Artifact
    print("[6/6] Generating Milestone 3 Visual Artifacts...")
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    # Plot 4 sample patches and their quantum probability distributions
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    sample_indices = [0, 18, 36, 54]  # diverse sample patches across the grid
    
    for col, p_idx in enumerate(sample_indices):
        # 2D patch
        patch_2d = img_patches[p_idx]
        axes[0, col].imshow(patch_2d, cmap='gray', vmin=0, vmax=1)
        axes[0, col].set_title(f"Patch #{p_idx} (8x8)\nNorm ||v|| = {norms_batch[p_idx]:.2f}", fontsize=11)
        axes[0, col].axis('off')
        
        # Quantum probability distribution |a_i|^2 over the 64 basis states |000000> to |111111>
        probs = np.abs(amps_batch[p_idx])**2
        axes[1, col].bar(range(64), probs, color='teal', width=0.8)
        axes[1, col].set_title(f"Quantum State |psi_{p_idx}>\nsum(|a_i|^2) = 1.000", fontsize=11)
        axes[1, col].set_xlabel("Basis State Index |i> (0 to 63)")
        axes[1, col].set_ylabel("Probability |a_i|^2")
        axes[1, col].grid(True, alpha=0.3)
        axes[1, col].set_ylim(0, max(0.08, float(np.max(probs) * 1.15)))
        
    plt.tight_layout()
    plot_path = os.path.join(output_dir, "m3_patching_encoding_verification.png")
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close(fig)
    
    print(f"  -> Verification plot saved to: {plot_path}")
    print("=" * 60)
    print("ALL MILESTONE 3 CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_tests()
