"""AI Generated for test case"""
"""
Experiment: test_preprocessing.py
Milestone 1 Verification Script
Team 03 - Quantum Image Denoising Using QFT

Validates:
1. Loading image files.
2. Converting to single-channel grayscale.
3. Resizing to 64x64 target dimension.
4. Normalizing to [0.0, 1.0] float range and roundtrip uint8 conversion.
5. Ingesting both Gaussian noise and Salt & Pepper noise.
6. Generating and saving visual comparison plots in outputs/.
"""

import os
import sys
import numpy as np

# Ensure src/ is accessible
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.preprocessing import (
    load_image,
    to_grayscale,
    resize_image,
    normalize_to_float,
    denormalize_to_uint8,
    add_gaussian_noise,
    add_salt_and_pepper_noise,
    prepare_image_pipeline,
    visualize_comparison,
    save_image
)


def run_unit_tests():
    print("=" * 60)
    print("Running Milestone 1: Image Preprocessing Unit Tests")
    print("=" * 60)
    
    # 1. Test normalization and denormalization roundtrip
    print("[1/5] Testing normalization & denormalization roundtrip...")
    dummy_uint8 = np.array([[0, 128], [200, 255]], dtype=np.uint8)
    norm = normalize_to_float(dummy_uint8)
    assert norm.shape == (2, 2), f"Shape mismatch: {norm.shape}"
    assert np.isclose(norm[0, 0], 0.0) and np.isclose(norm[1, 1], 1.0), "Normalized bounds error"
    assert norm.dtype == np.float64, "Float dtype mismatch"
    
    denorm = denormalize_to_uint8(norm)
    assert np.array_equal(dummy_uint8, denorm), "Roundtrip conversion altered values"
    print("  -> Passed: Normalization/Denormalization is accurate and preserves bounds.")
    
    # 2. Test Gaussian noise generation and clipping
    print("[2/5] Testing Gaussian noise injection...")
    dummy_clean = np.ones((64, 64), dtype=np.float64) * 0.5
    noisy_gauss = add_gaussian_noise(dummy_clean, mean=0.0, std=25.0, seed=42)
    assert noisy_gauss.shape == (64, 64), "Gaussian noise changed shape"
    assert noisy_gauss.min() >= 0.0 and noisy_gauss.max() <= 1.0, "Gaussian noise values clipped incorrectly"
    assert not np.allclose(noisy_gauss, dummy_clean), "Gaussian noise not applied"
    print(f"  -> Passed: Gaussian noise bounds valid ([{noisy_gauss.min():.3f}, {noisy_gauss.max():.3f}]).")
    
    # 3. Test Salt-and-Pepper noise generation
    print("[3/5] Testing Salt-and-Pepper noise injection...")
    noisy_sp = add_salt_and_pepper_noise(dummy_clean, amount=0.1, seed=42)
    assert noisy_sp.shape == (64, 64), "Salt & Pepper changed shape"
    assert noisy_sp.min() >= 0.0 and noisy_sp.max() <= 1.0, "S&P values out of bounds"
    salt_pixels = np.sum(np.isclose(noisy_sp, 1.0))
    pepper_pixels = np.sum(np.isclose(noisy_sp, 0.0))
    assert salt_pixels > 0 and pepper_pixels > 0, "Salt or pepper pixels missing"
    print(f"  -> Passed: Salt & Pepper successfully injected ({salt_pixels} salt, {pepper_pixels} pepper).")
    
    # 4. Test pipeline on sample dataset images
    print("[4/5] Testing full image pipeline on sample image...")
    sample_path = os.path.join(os.path.dirname(__file__), "..", "dataset", "images", "geometric_test.png")
    
    if not os.path.exists(sample_path):
        print("  -> Sample image not found. Generating sample images first...")
        import subprocess
        gen_script = os.path.join(os.path.dirname(__file__), "..", "dataset", "create_sample_images.py")
        subprocess.run([sys.executable, gen_script], check=True)
        
    clean, noisy = prepare_image_pipeline(sample_path, target_size=(64, 64), noise_level=25.0, seed=42)
    assert clean.shape == (64, 64), f"Pipeline target size error: {clean.shape}"
    assert clean.dtype == np.float64, "Pipeline clean image dtype error"
    assert noisy.shape == (64, 64), f"Pipeline noisy size error: {noisy.shape}"
    print(f"  -> Passed: Pipeline successfully loaded, grayscaled, resized to 64x64, and added noise.")
    
    # 5. Visual output generation
    print("[5/5] Generating visual verification artifacts...")
    output_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    os.makedirs(output_dir, exist_ok=True)
    
    plot_path = os.path.join(output_dir, "m1_preprocessing_verification.png")
    visualize_comparison(
        clean,
        noisy,
        title_orig="Original Clean (64x64)",
        title_noisy="Noisy Image (Gaussian std=25)",
        save_path=plot_path
    )
    
    clean_save_path = os.path.join(output_dir, "m1_clean_64x64.png")
    noisy_save_path = os.path.join(output_dir, "m1_noisy_64x64.png")
    save_image(clean, clean_save_path)
    save_image(noisy, noisy_save_path)
    
    print(f"  -> Clean image saved to: {clean_save_path}")
    print(f"  -> Noisy image saved to: {noisy_save_path}")
    print(f"  -> Verification plot saved to: {plot_path}")
    print("=" * 60)
    print("ALL MILESTONE 1 CHECKS PASSED SUCCESSFULLY!")
    print("=" * 60)


if __name__ == "__main__":
    run_unit_tests()
