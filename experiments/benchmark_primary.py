"""AI Generated Experiment (Too much to collect by hand, we generate using AI instead)"""
"""Run the primary matched patch FFT and QFT comparison."""

import csv
from pathlib import Path
from time import perf_counter

import numpy as np

from src.classical_fft import denoise_patch_fft
from src.evaluation import evaluate_all
from src.preprocessing import prepare_image_pipeline
from src.quantum_denoising import denoise_image_qft

ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIR = ROOT / "dataset" / "images"
IMAGE_NAMES = ("geometric", "checkerboard", "gradient")
SEED = 42
NOISE_LEVELS = {"gaussian": (15, 25), "salt_and_pepper": (0.03, 0.08)}
FILTERS = ("ideal", "gaussian", "butterworth")
PATCH_CUTOFFS = (1.5, 2.5, 3.5)
METHODS = ("Patch FFT", "QFT")
FIXED_FILTER = "gaussian"
FIXED_CUTOFF = 2.5


def load_case(image, size, noise, level):
    path = IMAGE_DIR / f"{image}_test.png"
    clean, noisy = prepare_image_pipeline(
        str(path), target_size=(size, size), noise_type=noise, noise_level=level, seed=SEED
    )
    case = dict(image=path.stem, size=size, noise=noise, level=level, seed=SEED)
    return clean, noisy, case


def metric_row(case, clean, output, method, *, filter_type="", cutoff="", grid="", seconds="", error=""):
    return dict(
        **case, method=method, filter=filter_type,
        patch_cutoff=cutoff if grid == "8x8" else "", cutoff_bins=cutoff,
        frequency_grid=grid, seconds=seconds, max_fft_qft_error=error,
        **evaluate_all(clean, output),
    )


def timed(method, *args):
    start = perf_counter()
    output = method(*args)
    return output, perf_counter() - start


def patch_rows(case, clean, noisy, filter_type, cutoff):
    fft, fft_seconds = timed(denoise_patch_fft, noisy, filter_type, cutoff)
    qft, qft_seconds = timed(denoise_image_qft, noisy, filter_type, cutoff)
    np.testing.assert_allclose(fft, qft, atol=1e-12, rtol=0)
    error = np.max(np.abs(fft - qft))
    return [
        metric_row(case, clean, output, method, filter_type=filter_type,
                   cutoff=cutoff, grid="8x8", seconds=seconds, error=error)
        for method, output, seconds in zip(METHODS, (fft, qft), (fft_seconds, qft_seconds))
    ]


def run_benchmark():
    """Run the 108 matched primary comparisons."""
    rows = []
    for image in IMAGE_NAMES:
        for noise, levels in NOISE_LEVELS.items():
            for level in levels:
                clean, noisy, case = load_case(image, 64, noise, level)
                rows.append(metric_row(case, clean, noisy, "noisy"))
                for filter_type in FILTERS:
                    for cutoff in PATCH_CUTOFFS:
                        rows.extend(patch_rows(case, clean, noisy, filter_type, cutoff))
    return rows


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_results(name, rows, expected_rows):
    if len(rows) != expected_rows:
        raise RuntimeError(f"{name}: expected {expected_rows} results, got {len(rows)}")
    path = ROOT / "outputs" / "project_experiments" / f"{name}.csv"
    write_csv(rows, path)
    print(f"Wrote {len(rows)} rows to {path}")


if __name__ == "__main__":
    save_results("primary", run_benchmark(), expected_rows=228)
