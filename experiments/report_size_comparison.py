"""Controlled size study for Chapter 5."""

from collections import defaultdict
from time import perf_counter
from unittest.mock import patch
from contextlib import ExitStack

import numpy as np

from experiments.benchmark_denoising import ROOT, NOISE_LEVELS, write_csv
from src import quantum_denoising as qd
from src.classical_fft import denoise_patch_fft
from src.evaluation import evaluate_all
from src.preprocessing import prepare_image_pipeline


def profiled_qft(image):
    times = defaultdict(float)

    def wrap(fn, stage):
        def measured(*args, **kwargs):
            start = perf_counter()
            value = fn(*args, **kwargs)
            times[stage] += perf_counter() - start
            return value
        return measured

    with ExitStack() as stack:
        for stage, functions in {
            "encoding": ["encode_image_patches"],
            "transforms": ["batch_apply_qft", "build_2d_qft_circuit", "build_2d_iqft_circuit"],
            "filtering": ["build_patch_filter_masks", "batch_apply_frequency_filter"],
            "reconstruction": ["decode_image_patches", "reconstruct_from_patches"],
        }.items():
            for name in functions:
                stack.enter_context(patch.object(qd, name, wrap(getattr(qd, name), stage)))
        start = perf_counter()
        output = qd.denoise_image_qft(image, "gaussian", 2.5)
        elapsed = perf_counter() - start
    return output, elapsed, times


def main():
    rows = []
    for path in sorted((ROOT / "dataset/images").glob("*_test.png")):
        for noise, levels in NOISE_LEVELS.items():
            for size in (64, 128, 256):
                clean, noisy = prepare_image_pipeline(str(path), (size, size), noise, levels[-1], 42)
                start = perf_counter()
                fft = denoise_patch_fft(noisy, "gaussian", 2.5)
                fft_time = perf_counter() - start
                qft, qft_time, stages = profiled_qft(noisy)
                np.testing.assert_allclose(fft, qft, atol=1e-12, rtol=0)
                rows.append(dict(image=path.stem, size=size, noise=noise, level=levels[-1], seed=42,
                                 fft_seconds=fft_time, qft_seconds=qft_time, **stages,
                                 max_error=np.max(np.abs(fft-qft)), noisy_psnr=evaluate_all(clean,noisy)["PSNR"],
                                 **evaluate_all(clean, qft)))
    write_csv(rows, ROOT / "outputs/report_size_profile.csv")


if __name__ == "__main__":
    main()
