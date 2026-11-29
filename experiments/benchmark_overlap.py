"""Compare overlapped and tiled patch filtering at a fixed Gaussian cutoff."""

from time import perf_counter

import numpy as np

from experiments.benchmark_denoising import NOISE_LEVELS, ROOT, denoise_patch_fft, write_csv
from src.evaluation import evaluate_all
from src.preprocessing import denoise_median_3x3, prepare_image_pipeline
from src.quantum_denoising import denoise_image_qft


def boundary_error(clean, result):
    """Mean error in adjacent-pixel jumps across the original 8×8 tile grid."""
    residual = result - clean
    row_jumps = np.diff(residual, axis=0)[7::8, :]
    col_jumps = np.diff(residual, axis=1)[:, 7::8]
    return float(np.mean(np.abs(np.concatenate((row_jumps.ravel(), col_jumps.ravel())))))


def run_overlap_benchmark():
    rows = []
    for path in sorted((ROOT / "dataset" / "images").glob("*_test.png")):
        for noise, levels in NOISE_LEVELS.items():
            for level in levels:
                for seed in (42, 43):
                    clean, noisy = prepare_image_pipeline(
                        str(path), noise_type=noise, noise_level=level, seed=seed
                    )
                    case = dict(image=path.stem, noise=noise, level=level, seed=seed)
                    methods = [("Noisy", "", lambda: noisy)]
                    for stride in (8, 4):
                        for label, denoise in (
                            ("Patch FFT", denoise_patch_fft), ("Patch QFT", denoise_image_qft)
                        ):
                            methods.append((label, stride, lambda fn=denoise, step=stride:
                                            fn(noisy, "gaussian", 2.5, stride=step)))
                    if noise == "salt_and_pepper":
                        methods.append(("3x3 median", "", lambda: denoise_median_3x3(noisy)))

                    for label, stride, denoise in methods:
                        start = perf_counter()
                        result = denoise()
                        elapsed = perf_counter() - start
                        if label == "Patch FFT":
                            reference = result
                        elif label == "Patch QFT":
                            np.testing.assert_allclose(result, reference, atol=1e-12, rtol=0)
                        rows.append(dict(
                            **case, method=label, stride=stride, seconds=elapsed if label != "Noisy" else "",
                            boundary_error=boundary_error(clean, result), **evaluate_all(clean, result),
                        ))
    return rows


if __name__ == "__main__":
    rows = run_overlap_benchmark()
    path = ROOT / "outputs" / "overlap_denoising_benchmark.csv"
    write_csv(rows, path)
    print(f"Wrote {len(rows)} rows to {path}")
    for noise in NOISE_LEVELS:
        groups = sorted({(row["method"], row["stride"]) for row in rows if row["noise"] == noise})
        for method, stride in groups:
            group = [row for row in rows if (row["noise"], row["method"], row["stride"]) == (noise, method, stride)]
            means = [np.mean([row[metric] for row in group]) for metric in ("PSNR", "SSIM", "boundary_error")]
            runtime = np.median([row["seconds"] for row in group]) if method != "Noisy" else 0
            print(f"{noise:16} {method:10} {str(stride):1}  PSNR {means[0]:.2f} dB  SSIM {means[1]:.3f}  "
                  f"boundary error {means[2]:.4f}  {runtime * 1000:.2f} ms")
