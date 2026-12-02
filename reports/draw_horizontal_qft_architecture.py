"""Draw a horizontal QFT system figure with report-ready technical insets."""

from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from src.preprocessing import add_gaussian_noise, add_salt_and_pepper_noise
from src.quantum_denoising import denoise_image_qft


ROOT = Path(__file__).resolve().parents[1]
SCALE = 2
WIDTH, HEIGHT = 1700, 661
INK, BODY, STROKE = "#17263A", "#34485F", "#516881"
WORKFLOW_BACKGROUND, WORKFLOW_ARROW = "#172B43", "#C3D8E9"
BLUE = ("#ECF5FD", "#87AECD")
PURPLE = ("#F1EDFA", "#A69ACD")
AMBER = ("#FFF2DD", "#C89451")
GREEN = ("#E8F4ED", "#89B19C")

canvas = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
draw = ImageDraw.Draw(canvas)


def pt(*coordinates):
    return tuple(round(c * SCALE) for c in coordinates)


def text(x, y, value, size=24, *, bold=False, color=INK, anchor="lt", width=None):
    face = ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size * SCALE)
    if width is not None:
        assert draw.textlength(value, font=face) <= width * SCALE, value
    draw.text(pt(x, y), value, font=face, fill=color, anchor=anchor)


def box(x, y, w, h, palette, radius=12):
    draw.rounded_rectangle(pt(x, y, x + w, y + h), radius * SCALE,
                           fill=palette[0], outline=palette[1], width=2 * SCALE)


def line(coords, color=STROKE, width=2):
    draw.line(pt(*coords), fill=color, width=width * SCALE)


def arrow(x0, x1, y, color=STROKE):
    line((x0, y, x1 - 11, y), color=color, width=5)
    draw.polygon([pt(x1, y), pt(x1 - 13, y - 9), pt(x1 - 13, y + 9)], fill=color)


def thumbnail(image, x, y, size, *, grid=False):
    enlarged = image.resize(pt(size, size), Image.Resampling.NEAREST)
    canvas.paste(enlarged, pt(x, y))
    draw.rectangle(pt(x, y, x + size - 0.5, y + size - 0.5), outline=STROKE, width=SCALE)
    if grid:
        for index in range(1, 8):
            offset = size * index / 8
            line((x + offset, y, x + offset, y + size), "#9BA8BA", width=1)
            line((x, y + offset, x + size, y + offset), "#9BA8BA", width=1)


def stage(x, w, title, description, palette):
    box(x, 153, w, 172, palette)
    size = {"Patch & encode": 24, "Low-pass filter": 22, "Decode & rebuild": 24}.get(title, 29)
    text(x + w / 2, 198, title, size, bold=True, anchor="mt", width=w - 16)
    line((x + w / 2 - 16, 241, x + w / 2 + 16, 241), color=palette[1], width=3)
    text(x + w / 2, 259, description, 19, color=BODY, anchor="mt", width=w - 16)


def detail_panel(x, w, title, palette):
    box(x, 404, w, 220, ("#FFFFFF", palette[1]), radius=12)
    text(x + 19, 421, title, 23, bold=True, width=w - 38)


def prepare_images():
    source = Image.open(ROOT / "outputs" / "m1_clean_64x64.png").convert("L")
    normalized = np.asarray(source) / 255.0
    gaussian = add_gaussian_noise(normalized, std=25 / 255, seed=42)
    impulse = add_salt_and_pepper_noise(normalized, amount=0.08, seed=42)
    restored = denoise_image_qft(gaussian, "gaussian", 2.5)

    def to_image(values):
        return Image.fromarray(np.rint(values * 255).astype(np.uint8))

    return source, to_image(gaussian), to_image(impulse), to_image(restored)


def filter_plot():
    left, right = 610, 905
    top, bottom = 470, 572
    height = bottom - top
    cutoff_x = left + (right - left) / 2.4
    for y in range(top, bottom, 12):
        line((cutoff_x, y, cutoff_x, min(y + 6, bottom)), "#B1A596", width=1)
    line((left, top, left, bottom, right, bottom), STROKE)
    ideal = "#263C60"
    gaussian = "#AA4E2E"
    butter = "#356F69"
    radii = np.linspace(0, 2.4, 121)
    line((left, top, cutoff_x, top, cutoff_x, bottom, right, bottom), ideal, width=3)
    for values, color in ((np.exp(-radii**2 / 2), gaussian),
                          (1 / (1 + radii**4), butter)):
        points = [(left + r / 2.4 * (right - left), bottom - h * height)
                  for r, h in zip(radii, values)]
        line([c for p in points for c in p], color, width=3)
    text(left - 5, top, "1", 15, color=BODY, anchor="rt")
    text(left - 5, bottom - 11, "0", 15, color=BODY, anchor="rt")
    text(cutoff_x, bottom + 6, "Cutoff", 15, color=BODY, anchor="mt")
    text(right, bottom + 6, "Frequency radius", 15, color=BODY, anchor="rt")
    for i, (label, color) in enumerate([
        ("Ideal", ideal),
        ("Gaussian", gaussian),
        ("Butterworth", butter),
    ]):
        y = 475 + 33 * i
        line((936, y + 8, 964, y + 8), color, width=3)
        text(974, y, label, 18, color=BODY, width=122)


def render():
    clean, gaussian, impulse, denoised = prepare_images()
    text(34, 25, "QFT image denoising system architecture", 43, bold=True)
    text(34, 77, "Simulated quantum transforms with classical frequency filtering", 23, color=BODY)
    box(16, 123, 1668, 248, (WORKFLOW_BACKGROUND, WORKFLOW_BACKGROUND), radius=18)

    thumbnail(clean, 33, 166, 150)
    text(108, 326, "Input image", 22, bold=True, anchor="mt", color="white")
    stage(203, 186, "Preprocess", "Prep + add noise", BLUE)
    stage(429, 199, "Patch & encode", "8 × 8 → 6 qubits", PURPLE)
    stage(668, 136, "2D QFT", "To spectrum", PURPLE)
    stage(844, 171, "Low-pass filter", "Apply one mask", AMBER)
    stage(1055, 136, "2D IQFT", "To spatial", PURPLE)
    stage(1231, 241, "Decode & rebuild", "Rescale + reassemble", GREEN)
    thumbnail(denoised, 1518, 166, 150)
    text(1593, 326, "Denoised image", 22, bold=True, anchor="mt", color="white", width=182)
    for start, end in [(183, 203), (389, 429), (628, 668), (804, 844),
                       (1015, 1055), (1191, 1231), (1472, 1518)]:
        arrow(start + 2, end - 2, 239, color=WORKFLOW_ARROW)

    line((527, 325, 527, 404), PURPLE[1])
    line((930, 325, 930, 404), AMBER[1])
    detail_panel(34, 522, "Patch encoding and 2D QFT", PURPLE)
    thumbnail(gaussian.crop((48, 32, 56, 40)), 58, 467, 102, grid=True)
    text(109, 579, "8 × 8 patch", 17, color=BODY, anchor="mt")
    arrow(173, 211, 514)
    text(228, 475, "64 normalized amplitudes", 19, bold=True, width=305)
    text(228, 502, "One 3-qubit QFT per register", 18, color=BODY, width=305)
    for index, label in enumerate(("Rows", "Columns")):
        x = 228 + index * 151
        text(x, 558, label, 16, color=BODY)
        for y in (550, 564, 578):
            line((x + 68, y, x + 144, y), STROKE)
        box(x + 87, 538, 42, 51, ("#FFFFFF", PURPLE[1]), radius=6)
        text(x + 108, 556, "QFT", 14, bold=True, anchor="mt")

    detail_panel(574, 542, "Low-pass frequency masks", AMBER)
    filter_plot()

    detail_panel(1134, 532, "Noisy input examples", BLUE)
    text(1153, 452, "64 × 64 grayscale input with one noise model applied", 17, color=BODY, width=494)
    for x, im, label, setting in [
        (1276, gaussian, "Gaussian noise", "σ = 25/255"),
        (1514, impulse, "Salt-and-pepper noise", "8% noise fraction"),
    ]:
        thumbnail(im, x - 46, 477, 92)
        text(x, 577, label, 17, bold=True, anchor="mt", width=212)
        text(x, 599, setting, 15, color=BODY, anchor="mt", width=212)

    output = ROOT / "outputs" / "qft_system_architecture_redesign.png"
    canvas.save(output, dpi=(300, 300), optimize=True)
    with Image.open(output) as result:
        assert result.size == (WIDTH * SCALE, HEIGHT * SCALE)
        result.verify()
    print(output)


if __name__ == "__main__":
    render()
