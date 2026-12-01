"""Local Streamlit demo for the image denoising experiments."""

from io import BytesIO
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageOps
import streamlit as st

from src.classical_fft import denoise_image_fft, denoise_patch_fft
from src.evaluation import evaluate_all
from src.preprocessing import (
    add_gaussian_noise,
    add_salt_and_pepper_noise,
    denoise_local_wiener,
    denoise_median_3x3,
    remove_isolated_specks,
    resize_image,
)
from src.quantum_denoising import denoise_image_qft


st.set_page_config(page_title="Quantum Image Denoising", layout="wide", initial_sidebar_state="expanded")
st.title("FFT vs. QFT Image Denoising")
st.caption("Upload an image, preview the noise, then run denoising when you’re ready.")

samples = Path(__file__).resolve().parent / "dataset" / "images"
upload = st.sidebar.file_uploader("Upload an image", type=["png", "jpg", "jpeg", "webp"])
use_sample = upload is None and st.sidebar.checkbox("Try a sample image")
if upload is None and not use_sample:
    st.stop()
st.sidebar.header("Noise preview")
noise = st.sidebar.selectbox("Add synthetic noise", ["None", "Gaussian", "Salt and pepper"])
if noise == "Gaussian":
    level = st.sidebar.slider("Gaussian standard deviation (0–255 scale)", 1, 80, 25)
elif noise == "Salt and pepper":
    level = st.sidebar.slider("Noise fraction", 0.01, 0.30, 0.05, 0.01)
st.sidebar.header("Filter controls")
filter_type = st.sidebar.selectbox("Low-pass filter", ["gaussian", "ideal", "butterworth"])
cutoff = st.sidebar.slider("Cutoff (patch frequency bins)", 0.5, 6.0, 2.5, 0.1)
with st.sidebar.expander("Advanced settings"):
    size = st.selectbox(
        "Grayscale processing size",
        [64, 128, 256],
        index=0,
        format_func=lambda size: f"{size}×{size}",
        help="Smaller sizes run faster in the QFT simulator.",
    )
    overlap = st.checkbox("Blend overlapping patches",
                          help="Uses a 4-pixel stride and blends patch edges. This takes longer "
                               "and can blur sharp detail.")
    if noise != "None":
        seed = st.number_input("Noise seed", min_value=0, max_value=2**32 - 1, value=42)
    adaptive = st.checkbox("Adaptive patch filtering",
                           help="Use stronger smoothing on flat patches and lighter smoothing on detailed patches.")
    show_wiener = st.checkbox("Include local Wiener filter", value=noise == "Gaussian")
    noise_std = None
    if adaptive or show_wiener:
        noise_std = (level if noise == "Gaussian" else st.slider(
            "Estimated Gaussian noise (0–255 scale)", 1, 80, 25,
            help="Use this estimate for grain already present in the uploaded image.",
        )) / 255
    show_median = st.checkbox("Include 3×3 median filter", value=noise == "Salt and pepper",
                              help="A spatial baseline for isolated bright and dark pixels.")
    despeckle = st.checkbox("Remove isolated specks first", value=noise == "Salt and pepper",
                            help="Replace isolated extreme pixels before both FFT and QFT. "
                                 "Useful for salt-and-pepper noise.")

st.caption(f"All methods process the same {size}×{size} grayscale input.")

source = upload if upload is not None else samples / "geometric_test.png"
try:
    with Image.open(source) as image:
        grayscale = np.asarray(ImageOps.exif_transpose(image).convert("L"))
except (OSError, ValueError, Image.DecompressionBombError):
    st.error("This image could not be read. Try another PNG, JPEG, or WebP file.")
    st.stop()

clean = resize_image(grayscale, (size, size)).astype(float) / 255
if noise == "Gaussian":
    # The preprocessing helper takes normalized noise for float images.
    noisy = add_gaussian_noise(clean, std=level / 255, seed=seed)
elif noise == "Salt and pepper":
    noisy = add_salt_and_pepper_noise(clean, amount=level, seed=seed)
else:
    noisy = clean.copy()


def compare():
    frequency_input, replaced = remove_isolated_specks(noisy) if despeckle else (noisy, 0)
    suffix = " + speck removal" if despeckle else ""
    stride = 4 if overlap else 8
    if adaptive:
        methods = [
            (f"FFT adaptive patches{suffix}", lambda: denoise_patch_fft(
                frequency_input, filter_type, cutoff, stride=stride, noise_std=noise_std)),
            (f"QFT adaptive patches{suffix}", lambda: denoise_image_qft(
                frequency_input, filter_type, cutoff, stride=stride, noise_std=noise_std)),
        ]
    else:
        methods = [
            (f"FFT denoised{suffix}", lambda: denoise_image_fft(frequency_input, filter_type, cutoff * size / 8)[0]),
            (f"QFT denoised (simulated){suffix}", lambda: denoise_image_qft(
                frequency_input, filter_type, cutoff, stride=stride)),
        ]
    if show_wiener:
        methods.append(("Wiener denoised", lambda: denoise_local_wiener(noisy, noise_std)))
    if show_median:
        methods.append(("Median denoised", lambda: denoise_median_3x3(noisy)))
    results = []
    for label, denoise in methods:
        start = perf_counter()
        pixels = denoise()
        results.append((label, pixels, (perf_counter() - start) * 1000))
    return results, replaced


input_label = "Input with synthetic noise" if noise != "None" else "Input image"
request = (noisy.tobytes(), filter_type, cutoff, overlap, show_median, despeckle, adaptive, show_wiener, noise_std)
if st.sidebar.button("Run denoising", type="primary"):
    with st.spinner("Running FFT and QFT denoising…"):
        st.session_state.denoising_result = (request, compare())

saved = st.session_state.get("denoising_result")
if saved is None or saved[0] != request:
    original_col, noisy_col = st.columns(2)
    original_col.image(np.rint(clean * 255).astype(np.uint8), width=240, caption="Original grayscale image")
    noise_caption = ("Gaussian noise · σ = " + str(level) + "/255" if noise == "Gaussian"
                     else f"Salt-and-pepper noise · {level:.0%}" if noise == "Salt and pepper"
                     else "Denoising input · no synthetic noise")
    noisy_col.image(np.rint(noisy * 255).astype(np.uint8), width=240, caption=noise_caption)
    st.stop()
results, replaced = saved[1]

preview, details = st.tabs(["Live comparison", "All results and metrics"])
with preview:
    labels = [item[0] for item in results]
    selected = st.selectbox("Compare input with", labels, index=1)
    before = np.rint(noisy * 255).astype(np.uint8)
    after = np.rint(results[labels.index(selected)][1] * 255).astype(np.uint8)
    delta = np.abs(before.astype(np.int16) - after)
    peak = int(delta.max())
    change_map = np.rint(delta * (255 / max(peak, 1))).astype(np.uint8)
    for col, title, pixels in zip(st.columns(3), [input_label, selected, "Difference"], [before, after, change_map]):
        col.markdown(f"**{title}**")
        col.image(pixels, width=176, clamp=True)
    st.caption(f"{np.count_nonzero(delta):,} pixels changed. The difference view scales the largest change ({peak}/255) to white. Black means unchanged.")

details.subheader("Denoised images")
if despeckle:
    details.caption(f"Replaced {replaced:,} suspected speck pixels before running both FFT and QFT.")
rendered = [np.rint(pixels * 255).astype(np.uint8) for _, pixels, _ in results]
for column, (label, _, _), pixels in zip(details.columns(len(results)), results, rendered):
    encoded = BytesIO()
    Image.fromarray(pixels).convert("RGB").save(encoded, format="PNG")
    png = encoded.getvalue()
    column.markdown(f"**{label}**")
    column.image(png, use_container_width=True)
    method = label.split()[0]
    column.download_button(f"Download {method} PNG", png, f"{method.lower()}_denoised.png", "image/png")

fft_pixels, qft_pixels = rendered[:2]
difference = np.abs(fft_pixels.astype(np.int16) - qft_pixels)
changed = np.count_nonzero(difference)
details.subheader("Where FFT and QFT differ")
if changed:
    largest = difference.max()
    details.write(
        f"The two PNGs differ at {changed:,} of {difference.size:,} pixels. "
        f"The mean difference is {difference.mean():.2f} and the largest is "
        f"{largest}, on a 0–255 brightness scale."
    )
    contrast = np.rint(difference * (255 / largest)).astype(np.uint8)
    details.image(contrast, width=256, caption="Absolute difference, contrast stretched. Black means equal.")
else:
    details.info("Both PNGs have the same pixel values. " + (
        "Adaptive patch FFT and QFT use the same patches and masks." if adaptive
        else "Smooth regions can survive both filters with little or no change."
    ))

details.subheader("Comparison")
rows = []
input_pixels = np.rint(noisy * 255).astype(np.uint8)
for label, pixels, milliseconds in ([(input_label, noisy, None), *results] if noise != "None" else results):
    row = {
        "Image": label,
        "Pixels changed from input": int(np.count_nonzero(np.rint(pixels * 255).astype(np.uint8) != input_pixels)),
        "Method runtime (ms)": f"{milliseconds:.2f}" if milliseconds is not None else "—",
    }
    if noise != "None":
        scores = evaluate_all(clean, pixels)
        row.update({"MSE": f"{scores['MSE']:.5f}", "PSNR (dB)": f"{scores['PSNR']:.2f}",
                    "SSIM": f"{scores['SSIM']:.3f}"})
    rows.append(row)
details.table(rows)
if despeckle:
    details.caption("FFT and QFT timings exclude the shared speck-removal pass.")
patch_layout = "overlapping patches with weighted blending" if overlap else "non-overlapping tiles"
if adaptive:
    details.caption(f"FFT and QFT use the same adaptive masks on 8×8 {patch_layout}. "
               "QFT uses local statevector simulation and classical masking.")
else:
    details.caption(f"FFT filters the full image. QFT uses 8×8 {patch_layout} "
               "with local statevector simulation and classical masking.")
