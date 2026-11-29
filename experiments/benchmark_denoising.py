"""Milestone 7: reproducible whole-image FFT and patch QFT benchmark."""

import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from src.classical_fft import denoise_image_fft, denoise_patch_fft
from src.evaluation import evaluate_all
from src.preprocessing import prepare_image_pipeline
from src.quantum_denoising import denoise_image_qft

ROOT = Path(__file__).resolve().parents[1]
NOISE_LEVELS = {"gaussian": (15, 25), "salt_and_pepper": (0.03, 0.08)}
FILTERS = ("ideal", "gaussian", "butterworth")
PATCH_CUTOFFS = (1.5, 2.5, 3.5)
METHODS = ("FFT", "Patch FFT", "QFT")


def run_benchmark():
    """Evaluate every configuration on the same noisy inputs for each seed."""
    rows = []
    images = sorted((ROOT / "dataset" / "images").glob("*_test.png"))
    if not images:
        raise FileNotFoundError("No benchmark images found.")
    for path in images:
        for noise, levels in NOISE_LEVELS.items():
            for level in levels:
                for seed in (42, 43):
                    clean, noisy = prepare_image_pipeline(
                        str(path), noise_type=noise, noise_level=level, seed=seed
                    )
                    case = dict(image=path.stem, noise=noise, level=level, seed=seed)
                    rows.append(dict(
                        **case, method="noisy", filter="", patch_cutoff="",
                        cutoff_bins="", seconds="", **evaluate_all(clean, noisy),
                    ))
                    for filter_type in FILTERS:
                        for patch_cutoff in PATCH_CUTOFFS:
                            # Match cutoff in cycles per pixel across transform sizes.
                            fft_cutoff = patch_cutoff * noisy.shape[0] / 8
                            for method in METHODS:
                                cutoff = fft_cutoff if method == "FFT" else patch_cutoff
                                start = perf_counter()
                                if method == "FFT":
                                    result = denoise_image_fft(noisy, filter_type, cutoff)[0]
                                elif method == "Patch FFT":
                                    result = denoise_patch_fft(noisy, filter_type, cutoff)
                                else:
                                    result = denoise_image_qft(noisy, filter_type, cutoff)
                                elapsed = perf_counter() - start
                                if method == "Patch FFT":
                                    patch_reference = result
                                elif method == "QFT":
                                    np.testing.assert_allclose(result, patch_reference, atol=1e-12, rtol=0)
                                rows.append(dict(
                                    **case, method=method, filter=filter_type,
                                    patch_cutoff=patch_cutoff, cutoff_bins=cutoff,
                                    seconds=elapsed, **evaluate_all(clean, result),
                                ))
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rows = run_benchmark()
    path = ROOT / "outputs" / "m7_denoising_benchmark.csv"
    write_csv(rows, path)
    print(f"Wrote {len(rows)} rows to {path}")
