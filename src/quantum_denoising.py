"""Milestone 6: end-to-end statevector simulation of QFT image denoising."""

import numpy as np

from .encoding import decode_image_patches, encode_image_patches
from .filtering import batch_apply_frequency_filter, build_patch_filter_masks
from .patching import extract_patches, reconstruct_from_patches
from .quantum_qft import batch_apply_qft, build_2d_iqft_circuit, build_2d_qft_circuit


def denoise_image_qft(
    image: np.ndarray,
    filter_type: str = "gaussian",
    cutoff: float = 2.5,
    order: int = 2,
    *,
    stride: int = 8,
    noise_std: float | None = None,
) -> np.ndarray:
    """Denoise a grayscale image in [0, 1] using 8×8 patches.

    The default stride of eight produces non-overlapping patches. A stride of
    four blends overlapping results. The patch grid must cover the image exactly.
    Supplying noise_std in normalized units enables an adaptive cutoff per patch.
    Frequency filtering multiplies the complex statevector amplitudes.
    """
    image = np.asarray(image)
    if image.size == 0 or np.iscomplexobj(image) or not np.all(
        np.isfinite(image) & (image >= 0) & (image <= 1)
    ):
        raise ValueError("Expected a nonempty grayscale image with values in [0, 1].")

    patches, grid = extract_patches(image, stride=stride)
    mask = build_patch_filter_masks(patches, filter_type, cutoff, order, noise_std=noise_std)
    amplitudes, patch_norms = encode_image_patches(patches)
    spectrum = batch_apply_qft(amplitudes, build_2d_qft_circuit())
    filtered, residual_norms = batch_apply_frequency_filter(spectrum, mask, centered_mask=False)

    # Normalize for statevector evolution, then restore both scales when
    # decoding. A zero residual has no post-selected state and decodes to zero.
    normalized = np.divide(
        filtered,
        residual_norms[:, None],
        out=np.zeros_like(filtered),
        where=residual_norms[:, None] > 0,
    )
    normalized[residual_norms == 0, 0] = 1
    spatial = batch_apply_qft(normalized, build_2d_iqft_circuit())
    decoded = decode_image_patches(spatial, patch_norms * residual_norms)
    return np.clip(reconstruct_from_patches(decoded, grid, stride=stride), 0, 1)
