"""AI Generated Experiment (We already collect my hand in the app, this is just to verify)"""
"""Compare patch FFT and QFT reconstruction quality at three image sizes."""

from experiments.benchmark_primary import (
    FIXED_CUTOFF,
    FIXED_FILTER,
    IMAGE_NAMES,
    NOISE_LEVELS,
    load_case,
    metric_row,
    patch_rows,
    save_results,
)


def iter_size_cases():
    for image in IMAGE_NAMES:
        for size in (64, 128, 256):
            for noise, levels in NOISE_LEVELS.items():
                yield load_case(image, size, noise, levels[-1])


def run_size_study():
    rows = []
    for clean, noisy, case in iter_size_cases():
        rows.append(metric_row(case, clean, noisy, "noisy"))
        rows.extend(patch_rows(case, clean, noisy, FIXED_FILTER, FIXED_CUTOFF))
    for row in rows:
        del row["seconds"]
    return rows


if __name__ == "__main__":
    save_results("image_size", run_size_study(), expected_rows=54)
