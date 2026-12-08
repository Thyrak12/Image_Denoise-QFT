"""AI Generated Experiment (We already collect my hand in the app, this is just to verify)"""
"""Measure classical patch FFT and simulated QFT denoising time."""

import numpy as np

from experiments.benchmark_image_size import iter_size_cases
from experiments.benchmark_primary import FIXED_CUTOFF, FIXED_FILTER, METHODS, save_results, timed
from src.classical_fft import denoise_patch_fft
from src.quantum_denoising import denoise_image_qft


def run_timing_study():
    rows = []
    for _, noisy, case in iter_size_cases():
        fft, fft_seconds = timed(denoise_patch_fft, noisy, FIXED_FILTER, FIXED_CUTOFF)
        qft, qft_seconds = timed(denoise_image_qft, noisy, FIXED_FILTER, FIXED_CUTOFF)
        np.testing.assert_allclose(fft, qft, atol=1e-12, rtol=0)
        for method, seconds in zip(METHODS, (fft_seconds, qft_seconds)):
            rows.append(dict(**case, method=method, filter=FIXED_FILTER,
                             cutoff_bins=FIXED_CUTOFF, frequency_grid="8x8", seconds=seconds))
    return rows


if __name__ == "__main__":
    save_results("fft_qft_timing", run_timing_study(), expected_rows=36)
