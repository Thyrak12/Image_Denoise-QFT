"""Benchmark selective speck removal before FFT and simulated QFT."""

from statistics import mean

from experiments.benchmark_denoising import NOISE_LEVELS, ROOT, write_csv
from src.classical_fft import denoise_image_fft
from src.evaluation import evaluate_all
from src.preprocessing import denoise_median_3x3, prepare_image_pipeline, remove_isolated_specks
from src.quantum_denoising import denoise_image_qft


def run_benchmark():
    rows = []
    for path in sorted((ROOT / "dataset" / "images").glob("*_test.png")):
        for level in NOISE_LEVELS["salt_and_pepper"]:
            for seed in (42, 43):
                clean, noisy = prepare_image_pipeline(
                    str(path), noise_type="salt_and_pepper", noise_level=level, seed=seed
                )
                cleaned, replaced = remove_isolated_specks(noisy)
                # Same Gaussian cutoffs as the app's defaults at 64×64.
                methods = {
                    "Noisy": noisy,
                    "3x3 median": denoise_median_3x3(noisy),
                    "Speck removal alone": cleaned,
                    "FFT": denoise_image_fft(noisy, "gaussian", 20)[0],
                    "QFT": denoise_image_qft(noisy, "gaussian", 2.5),
                    "Speck removal + FFT": denoise_image_fft(cleaned, "gaussian", 20)[0],
                    "Speck removal + QFT": denoise_image_qft(cleaned, "gaussian", 2.5),
                }
                for method, result in methods.items():
                    rows.append(dict(
                        image=path.stem, noise_level=level, seed=seed, method=method,
                        replaced_pixels=replaced if method.startswith("Speck removal") else 0,
                        **evaluate_all(clean, result),
                    ))
    return rows


if __name__ == "__main__":
    rows = run_benchmark()
    path = ROOT / "outputs" / "despeckle_denoising_benchmark.csv"
    write_csv(rows, path)
    print(f"Wrote {len(rows)} rows to {path}")
    for method in dict.fromkeys(row["method"] for row in rows):
        group = [row for row in rows if row["method"] == method]
        psnr = mean(row["PSNR"] for row in group)
        ssim = mean(row["SSIM"] for row in group)
        print(f"{method:22} PSNR {psnr:5.2f} dB   SSIM {ssim:.3f}")
