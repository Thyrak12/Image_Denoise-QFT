"""Streamlit workspace for comparing FFT and simulated QFT image denoising."""

from dataclasses import astuple, dataclass
from html import escape
from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from src.classical_fft import denoise_patch_fft
from src.evaluation import evaluate_all
from src.preprocessing import (
    add_gaussian_noise,
    add_salt_and_pepper_noise,
    denoise_local_wiener,
    denoise_median_3x3,
    denormalize_to_uint8,
    remove_isolated_specks,
    resize_image,
)
from src.quantum_denoising import denoise_image_qft


ROOT = Path(__file__).resolve().parent
SAMPLES = {
    "Geometric pattern": "geometric_test.png",
    "Checkerboard": "checkerboard_test.png",
    "Smooth gradient": "gradient_test.png",
}


@dataclass(frozen=True)
class Settings:
    size: int
    noise: str
    noise_level: float
    seed: int
    filter_type: str
    cutoff: float
    adaptive: bool
    overlap: bool
    despeckle: bool
    show_wiener: bool
    show_median: bool
    noise_std: float | None


def read_settings(use_sample: bool) -> Settings:
    noise = st.selectbox(
        "Added noise", ["None", "Gaussian", "Salt and pepper"],
        index=1 if use_sample else 0,
        key="sample_noise" if use_sample else "upload_noise",
        help="Add repeatable noise to measure how well the methods recover the original image.",
    )
    noise_level = 0.0
    if noise == "Gaussian":
        noise_level = st.slider("Noise strength", 1, 80, 25, help="Standard deviation on a 0–255 scale.") / 255
    elif noise == "Salt and pepper":
        noise_level = st.slider("Pixels affected", 1, 30, 5, format="%d%%") / 100

    with st.expander("Advanced settings", icon=":material/tune:"):
        size = st.selectbox(
            "Processing size", [64, 128, 256], format_func=lambda side: f"{side} × {side}",
            help="The app resizes images to this square size. Smaller images run faster in the QFT simulator.",
        )
        filter_type = st.selectbox("Low-pass filter", ["gaussian", "ideal", "butterworth"], format_func=str.title)
        cutoff = st.slider(
            "Frequency cutoff", 0.5, 6.0, 2.5, 0.1,
            help="Lower values remove more fine detail. The scale is in 8 × 8 patch frequency bins.",
        )
        adaptive = st.checkbox("Adapt cutoff to each patch", help="Smooth flat areas more than detailed areas.")
        overlap = st.checkbox("Blend overlapping patches", help="Uses a 4-pixel stride and takes longer to run.")
        despeckle = st.checkbox(
            "Remove isolated specks first", value=noise == "Salt and pepper", key=f"despeckle_{noise}",
            help="Replace isolated bright and dark pixels before running FFT and QFT.",
        )
        st.markdown("**Additional methods**")
        show_wiener = st.checkbox("Local Wiener filter", value=noise == "Gaussian", key=f"wiener_{noise}")
        show_median = st.checkbox("3 × 3 median filter", value=noise == "Salt and pepper", key=f"median_{noise}")
        noise_std = None
        if adaptive or show_wiener:
            noise_std = noise_level if noise == "Gaussian" else st.slider(
                "Estimated Gaussian noise", 1, 80, 25, help="Standard deviation on a 0–255 scale.",
            ) / 255
        seed = 42
        if noise != "None":
            seed = st.number_input("Noise seed", min_value=0, max_value=2**32 - 1, value=seed)

    return Settings(
        size=size, noise=noise, noise_level=noise_level, seed=seed, filter_type=filter_type,
        cutoff=cutoff, adaptive=adaptive, overlap=overlap, despeckle=despeckle,
        show_wiener=show_wiener, show_median=show_median, noise_std=noise_std,
    )


def add_noise(image, settings):
    if settings.noise == "Gaussian":
        return add_gaussian_noise(image, std=settings.noise_level, seed=settings.seed)
    if settings.noise == "Salt and pepper":
        return add_salt_and_pepper_noise(image, amount=settings.noise_level, seed=settings.seed)
    return image


def denoise(noisy, settings):
    frequency_input, replaced = remove_isolated_specks(noisy) if settings.despeckle else (noisy, 0)
    stride = 4 if settings.overlap else 8
    filter_args = (frequency_input, settings.filter_type, settings.cutoff)
    noise_std = settings.noise_std if settings.adaptive else None
    methods = [
        ("Classical FFT", "fft", lambda: denoise_patch_fft(*filter_args, stride=stride, noise_std=noise_std)),
        ("Simulated QFT", "qft", lambda: denoise_image_qft(
            *filter_args, stride=stride, noise_std=noise_std,
        )),
    ]
    if settings.show_wiener:
        methods.append(("Local Wiener", "wiener", lambda: denoise_local_wiener(noisy, settings.noise_std)))
    if settings.show_median:
        methods.append(("3 × 3 median", "median", lambda: denoise_median_3x3(noisy)))
    results = []
    for label, key, method in methods:
        start = perf_counter()
        pixels = method()
        results.append((label, key, pixels, (perf_counter() - start) * 1000))
    return results, replaced


def image_card(label, pixels, key, *, download=False):
    with st.container(border=True, key=f"image-{key}", gap="small"):
        st.markdown(f"**{label}**")
        st.image(pixels, width="stretch", output_format="PNG", alt=label)
        if download:
            png = BytesIO()
            Image.fromarray(pixels).convert("RGB").save(png, format="PNG")
            method = key.upper() if key in ("fft", "qft") else key.title()
            st.download_button(
                f"Download {method}", png.getvalue(), f"{key}_denoised.png", "image/png",
                key=f"download-{key}", icon=":material/download:", width="stretch", on_click="ignore",
                help=f"Download the {label} result as a PNG.",
            )


def show_preview(clean, noisy, has_noise):
    if has_noise:
        original, input_image = st.columns(2)
        with original:
            image_card("Original grayscale", denormalize_to_uint8(clean), "original-preview")
        with input_image:
            image_card("Denoising input", denormalize_to_uint8(noisy), "noisy-preview")
    else:
        with st.container(width=360):
            image_card("Denoising input", denormalize_to_uint8(clean), "single-preview")


def show_metrics(clean, noisy, results, has_noise):
    input_pixels = denormalize_to_uint8(noisy)
    reference = [("Denoising input", None, noisy, None)] if has_noise else []
    rows = []
    for label, _, pixels, milliseconds in [*reference, *results]:
        row = {
            "Method": label,
            "Runtime (ms)": milliseconds,
            "Pixels changed": int(np.count_nonzero(denormalize_to_uint8(pixels) != input_pixels)),
        }
        if has_noise:
            scores = evaluate_all(clean, pixels)
            row.update({"PSNR (dB)": scores["PSNR"], "SSIM": scores["SSIM"], "MSE": scores["MSE"]})
        rows.append(row)

    if has_noise:
        st.caption("Scores use the original grayscale image as the reference. Higher PSNR and SSIM and lower MSE indicate a closer match.")
    else:
        st.caption("Add synthetic noise to compare each result with the original using PSNR, SSIM, and MSE.")
    st.dataframe(rows, hide_index=True, column_config={
        "Runtime (ms)": st.column_config.NumberColumn(format="%.2f"),
        "PSNR (dB)": st.column_config.NumberColumn(format="%.2f"),
        "SSIM": st.column_config.NumberColumn(format="%.3f"),
        "MSE": st.column_config.NumberColumn(format="%.5f"),
    })


def show_difference(before, after):
    difference = np.abs(before.astype(np.int16) - after)
    changed = np.count_nonzero(difference)
    if not changed:
        st.info("The selected images have identical pixel values.", icon=":material/check_circle:")
        return

    largest = difference.max()
    contrast = np.rint(difference * (255 / largest)).astype(np.uint8)
    stats, map_panel = st.columns([1.2, 1], gap="medium")
    with stats:
        st.metric("Pixels that differ", f"{changed:,} of {difference.size:,}")
        st.metric("Mean difference", f"{difference.mean():.2f} / 255")
        st.metric("Largest difference", f"{largest} / 255")
    with map_panel:
        image_card("Absolute difference", contrast, "difference")
        st.caption("Contrast is stretched to reveal small changes. Black pixels match.")


def show_results(clean, noisy, settings, results, replaced):
    has_noise = settings.noise != "None"
    input_pixels = denormalize_to_uint8(noisy)
    rendered = [denormalize_to_uint8(pixels) for _, _, pixels, _ in results]
    images, metrics, difference = st.tabs(["Images", "Metrics", "Difference map"])
    with images:
        input_column, *method_columns = st.columns(3)
        with input_column:
            image_card("Denoising input", input_pixels, "input-result")
        for column, (label, key, _, _), pixels in zip(method_columns, results[:2], rendered[:2]):
            with column:
                image_card(label, pixels, key, download=True)

        if len(results) > 2:
            with st.expander("Additional results"):
                for column, (label, key, _, _), pixels in zip(st.columns(2), results[2:], rendered[2:]):
                    with column:
                        image_card(label, pixels, key, download=True)

        if has_noise:
            with st.expander("View original grayscale image"):
                st.image(denormalize_to_uint8(clean), width=280, output_format="PNG", alt="Original grayscale image")
    with metrics:
        show_metrics(clean, noisy, results, has_noise)
        if settings.despeckle:
            st.caption(f"The shared speck-removal pass replaced {replaced:,} pixels. Its time is excluded from FFT and QFT runtimes.")
    with difference:
        comparisons = {
            f"Input vs. {label}": (input_pixels, pixels)
            for (label, _, _, _), pixels in zip(results, rendered)
        }
        comparisons["Classical FFT vs. Simulated QFT"] = tuple(rendered[:2])
        selected = st.selectbox("Compare images", list(comparisons), index=1)
        show_difference(*comparisons[selected])

    patch_layout = "overlapping 8 × 8 patches" if settings.overlap else "8 × 8 tiles"
    mask = "adaptive masks" if settings.adaptive else "frequency masks"
    st.caption(f"FFT and simulated QFT apply the same {mask} to {patch_layout}.")


def main():
    st.set_page_config(page_title="Image Denoising Studio", page_icon=":material/blur_on:", layout="wide")
    st.html(ROOT / ".streamlit" / "studio.css")
    st.html("""
        <header class="studio-hero">
            <div class="studio-intro">
                <h1>Image Denoising Studio</h1>
                <p>Compare classical FFT and simulated quantum Fourier transform on the same image.</p>
            </div>
            <div class="studio-illustration" aria-hidden="true"></div>
        </header>
    """)

    controls, workspace = st.columns([1, 2.25], gap="medium")
    with controls, st.container(border=True, key="controls"):
        st.markdown("## Image & settings")
        use_sample = st.segmented_control(
            "Image source", ["Sample", "Upload"], default="Sample", required=True, width="stretch",
        ) == "Sample"
        if use_sample:
            source_name = st.selectbox("Sample image", list(SAMPLES))
            source = ROOT / "dataset" / "images" / SAMPLES[source_name]
        else:
            source = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
            source_name = source.name if source is not None else ""

        settings = read_settings(use_sample)
        clean = None
        image_error = False
        if source is not None:
            try:
                with Image.open(source) as image:
                    grayscale = np.asarray(ImageOps.exif_transpose(image).convert("L"))
                clean = resize_image(grayscale, (settings.size, settings.size)).astype(float) / 255
            except (OSError, ValueError, Image.DecompressionBombError):
                image_error = True

        run = st.button(
            "Run denoising", type="primary", icon=":material/play_arrow:",
            width="stretch", disabled=clean is None,
        )

    with workspace, st.container(border=True, key="workspace"):
        if clean is None:
            st.markdown("## Image preview")
            if image_error:
                st.error("This image could not be read. Choose another PNG, JPEG, or WebP file.")
            else:
                st.info("Upload a PNG, JPEG, or WebP to preview it here.", icon=":material/image:")
            return

        noisy = add_noise(clean, settings)
        request = (astuple(settings), clean.tobytes())
        saved = st.session_state.get("denoising_result")
        matches_request = saved is not None and saved[0] == request
        title = "Denoising results" if run or matches_request else "Image preview"
        st.html(f"""
            <div class="workspace-heading">
                <h2>{title}</h2>
                <p class="source-details">{escape(source_name)} · {settings.size} × {settings.size} grayscale</p>
            </div>
        """)
        if run:
            with st.spinner("Running FFT and simulated QFT…"):
                comparison = denoise(noisy, settings)
            st.session_state.denoising_result = (request, comparison)
            show_results(clean, noisy, settings, *comparison)
        elif matches_request:
            show_results(clean, noisy, settings, *saved[1])
        else:
            show_preview(clean, noisy, settings.noise != "None")
            with st.container(key="preview-note", border=True):
                message = "Settings changed. Run denoising to refresh the comparison." if saved else (
                    "Run denoising to compare the results and download either image."
                )
                st.caption(message)


if __name__ == "__main__":
    main()
