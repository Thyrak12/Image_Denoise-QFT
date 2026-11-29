"""Compare fixed, adaptive, and Wiener filtering on synthetic Gaussian noise."""

from statistics import mean
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np

from experiments.benchmark_denoising import NOISE_LEVELS, ROOT, write_csv
from src.classical_fft import denoise_image_fft, denoise_patch_fft
from src.evaluation import evaluate_all
from src.preprocessing import denoise_local_wiener, prepare_image_pipeline
from src.quantum_denoising import denoise_image_qft


def run_benchmark():
    rows = []
    crop_example = {}
    for path in sorted((ROOT / "dataset" / "images").glob("*_test.png")):
        for level in NOISE_LEVELS["gaussian"]:
            for seed in (42, 43):
                clean, noisy = prepare_image_pipeline(str(path), noise_level=level, seed=seed)
                noise_std = level / 255
                methods = {
                    "Noisy": lambda: noisy,
                    "Whole-image FFT": lambda: denoise_image_fft(noisy, "gaussian", 20)[0],
                    "Fixed patch FFT": lambda: denoise_patch_fft(noisy, "gaussian", 2.5),
                    "Fixed patch QFT": lambda: denoise_image_qft(noisy, "gaussian", 2.5),
                    "Adaptive patch FFT": lambda: denoise_patch_fft(noisy, "gaussian", 2.5, noise_std=noise_std),
                    "Adaptive patch QFT": lambda: denoise_image_qft(noisy, "gaussian", 2.5, noise_std=noise_std),
                    "Local Wiener": lambda: denoise_local_wiener(noisy, noise_std),
                }
                example = (path.stem, level, seed) == ("geometric_test", 25, 42)
                if example:
                    crop_example["Clean reference"] = clean
                results = {}
                for method, denoise in methods.items():
                    start = perf_counter()
                    pixels = denoise()
                    elapsed = perf_counter() - start
                    results[method] = pixels
                    rows.append(dict(
                        image=path.stem, noise_level=level, seed=seed, method=method,
                        seconds=elapsed if method != "Noisy" else "",
                        **evaluate_all(clean, pixels),
                    ))
                    if example:
                        crop_example[method] = pixels
                for mode in ("Fixed", "Adaptive"):
                    np.testing.assert_allclose(
                        results[f"{mode} patch QFT"], results[f"{mode} patch FFT"], atol=1e-12, rtol=0
                    )
    return rows, crop_example


def save_crop_comparison(images, path):
    labels = ("Clean reference", "Noisy", "Whole-image FFT",
              "Fixed patch QFT", "Adaptive patch QFT", "Local Wiener")
    fig, axes = plt.subplots(2, 3, figsize=(9, 6), layout="constrained")
    for ax, label in zip(axes.flat, labels):
        crop = images[label][16:40, 16:40]
        ax.imshow(crop, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    fig.suptitle("Gaussian noise · geometric image · σ = 25 / 255")
    fig.savefig(path, dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    rows, example = run_benchmark()
    output = ROOT / "outputs"
    write_csv(rows, output / "gaussian_adaptive_benchmark.csv")
    save_crop_comparison(example, output / "gaussian_adaptive_edge_crop.png")
    print(f"Wrote {len(rows)} evaluations and an edge crop comparison to {output}")
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        print(f"{method:20} PSNR {mean(row['PSNR'] for row in group):.2f} dB   "
              f"SSIM {mean(row['SSIM'] for row in group):.3f}")
