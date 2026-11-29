"""Verify Milestone 6 with python -B -m experiments.test_quantum_denoising."""

from pathlib import Path
import unittest

import numpy as np

from src.evaluation import evaluate_all
from src.filtering import build_filter_mask
from src.patching import extract_patches, reconstruct_from_patches
from src.preprocessing import prepare_image_pipeline, save_image
from src.quantum_denoising import denoise_image_qft


class QuantumDenoisingTests(unittest.TestCase):
    def test_filter_matches_patch_fft(self):
        image = np.random.default_rng(42).random((16, 24))
        image[:8, :8] = 0
        for stride in (4, 8):
            patches, grid = extract_patches(image, stride=stride)
            for filter_type in ("ideal", "gaussian", "butterworth"):
                with self.subTest(filter_type=filter_type, stride=stride):
                    mask = build_filter_mask(filter_type=filter_type, centered=False)
                    spatial = np.fft.ifft2(np.fft.fft2(patches) * mask).real
                    expected = np.clip(reconstruct_from_patches(spatial, grid, stride=stride), 0, 1)
                    actual = denoise_image_qft(image, filter_type=filter_type, stride=stride)
                    np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_all_pass_preserves_image(self):
        image = np.random.default_rng(42).random((8, 16))
        for stride in (4, 8):
            with self.subTest(stride=stride):
                actual = denoise_image_qft(image, filter_type="ideal", cutoff=8, stride=stride)
                np.testing.assert_allclose(actual, image, atol=1e-12, rtol=0)


def show_example():
    root = Path(__file__).resolve().parents[1]
    image = root / "dataset" / "images" / "geometric_test.png"
    clean, noisy = prepare_image_pipeline(str(image))
    denoised = denoise_image_qft(noisy)
    print("Noisy:", evaluate_all(clean, noisy))
    print("QFT:", evaluate_all(clean, denoised))
    save_image(denoised, str(root / "outputs" / "m6_qft_denoised.png"))


if __name__ == "__main__":
    if unittest.main(exit=False).result.wasSuccessful():
        show_example()
    else:
        raise SystemExit(1)
