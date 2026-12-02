"""Render a report figure for the simulated QFT denoising pipeline."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


SCALE = 2
WIDTH, HEIGHT = 1160, 1512
INK = "#142339"
BODY = "#34475D"
LINE = "#8093AA"
PALE_BLUE = "#EEF5FC"
BLUE = "#ABC6E4"
PALE_PURPLE = "#F1EEFB"
PURPLE = "#B7A9DC"
PALE_AMBER = "#FCF4E9"
AMBER = "#D8B78A"
PALE_GREEN = "#EDF6F2"
GREEN = "#A6CDBB"

image = Image.new("RGB", (WIDTH * SCALE, HEIGHT * SCALE), "white")
draw = ImageDraw.Draw(image)


def font(size, bold=False):
    return ImageFont.truetype("arialbd.ttf" if bold else "arial.ttf", size * SCALE)


def point(x, y):
    return x * SCALE, y * SCALE


def label(x, y, text, size, *, bold=False, color=INK, max_width=None):
    face = font(size, bold)
    if max_width is not None:
        assert draw.textlength(text, font=face) <= max_width * SCALE, text
    draw.text(point(x, y), text, font=face, fill=color, anchor="lt")


def box(x, y, w, h, fill, outline, radius=14):
    draw.rounded_rectangle(
        (*point(x, y), *point(x + w, y + h)), radius * SCALE,
        fill=fill, outline=outline, width=2 * SCALE,
    )


def arrow(top, bottom):
    x = WIDTH // 2
    draw.line((*point(x, top), *point(x, bottom - 9)), fill=LINE, width=3 * SCALE)
    draw.polygon([point(x - 8, bottom - 10), point(x + 8, bottom - 10), point(x, bottom)], fill=LINE)


def stage(y, title, description, *, fill="#F6F8FB", stroke="#C8D3DF"):
    box(24, y, 1112, 91, fill, stroke)
    label(48, y + 13, title, 31, bold=True, max_width=1064)
    label(48, y + 52, description, 27, color=BODY, max_width=1064)


def option(x, y, title, lines, stroke):
    box(x, y, 344, 99, "#FFFFFF", stroke, radius=9)
    label(x + 12, y + 10, title, 27, bold=True, max_width=320)
    for i, line in enumerate(lines):
        label(x + 12, y + 43 + i * 25, line, 24, color=BODY, max_width=320)


def render():
    label(24, 23, "QFT image denoising system architecture", 49, bold=True, max_width=1112)
    label(24, 84, "Patch-based workflow with simulated quantum transforms", 27, color=BODY)

    box(24, 126, 1112, 339, PALE_BLUE, BLUE)
    label(48, 142, "1  Image preprocessing", 35, bold=True)
    box(48, 189, 1064, 81, "white", BLUE, radius=9)
    label(60, 199, "Prepare the image", 28, bold=True)
    label(60, 232, "Load the image, convert to grayscale, resize to 64 × 64, and scale to [0, 1].",
          27, color=BODY, max_width=1038)
    arrow(274, 297)
    label(48, 305, "Inject one noise model to produce the test input", 27, bold=True)
    box(48, 343, 524, 102, "white", BLUE, radius=9)
    label(60, 353, "Gaussian noise", 27, bold=True)
    label(60, 386, "Add zero-mean random grain to each pixel.", 24, color=BODY, max_width=500)
    label(60, 412, "Use σ = 15/255 or 25/255 and clip to [0, 1].", 24, color=BODY, max_width=500)
    box(588, 343, 524, 102, "white", BLUE, radius=9)
    label(600, 353, "Salt-and-pepper noise", 27, bold=True)
    label(600, 386, "Randomly set pixels to black (0) or white (1).", 24, color=BODY, max_width=500)
    label(600, 412, "Use a noise fraction of 3% or 8%.", 24, color=BODY, max_width=500)

    arrow(469, 491)
    stage(495, "2  Patch extraction",
          "Split the noisy image into 8 × 8 patches (64 patches at stride 8).")
    arrow(590, 612)
    stage(616, "3  Amplitude encoding",
          "Flatten each patch, save its norm, and encode 64 normalized values in 6 qubits.")
    arrow(711, 733)
    stage(737, "4  Two-dimensional QFT",
          "Simulate the forward transform on separate 3-qubit row and column registers.",
          fill=PALE_PURPLE, stroke=PURPLE)

    arrow(832, 854)
    box(24, 858, 1112, 209, PALE_AMBER, AMBER)
    label(48, 872, "5  Low-pass frequency filtering", 31, bold=True)
    label(48, 909, "Choose one mask and multiply it into the frequency amplitudes classically.",
          27, color=BODY, max_width=1064)
    option(48, 948, "Ideal", ("Keeps frequencies inside", "the cutoff and blocks the rest."), AMBER)
    option(408, 948, "Gaussian", ("Gradually attenuates", "higher frequencies."), AMBER)
    option(768, 948, "Butterworth", ("Uses an order-2 roll-off", "around the cutoff."), AMBER)

    arrow(1071, 1093)
    stage(1097, "6  Inverse QFT (IQFT)",
          "Save the filtered norm, normalize the amplitudes, and apply the 2D inverse transform.",
          fill=PALE_PURPLE, stroke=PURPLE)
    arrow(1192, 1214)
    stage(1218, "7  Decode pixel values",
          "Rescale the real amplitudes using both saved norms and reshape to 8 × 8.")
    arrow(1313, 1335)
    stage(1339, "8  Reconstruct the denoised image",
          "Restore the patch grid, blend overlaps if used, and clip pixels to [0, 1].",
          fill=PALE_GREEN, stroke=GREEN)

    label(24, 1452, "Noise levels shown are those used in the 64 × 64 benchmark.", 24, color=BODY)
    output = Path(__file__).resolve().parents[1] / "outputs" / "qft_denoising_system_architecture.png"
    image.save(output, dpi=(300, 300))
    with Image.open(output) as saved:
        assert saved.size == (WIDTH * SCALE, HEIGHT * SCALE)
        saved.verify()
    print(output)


if __name__ == "__main__":
    render()
