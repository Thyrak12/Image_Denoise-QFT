"""Render the QFT workflow with a description connected to each stage."""

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont


STAGES = (
    (("Prepare", "image"), ("Convert to grayscale.", "Resize to 64 × 64.", "Scale pixels to [0, 1]."), "blue"),
    (("Inject", "noise"), ("Choose one type.", "Gaussian adds grain.", "Salt-and-pepper adds black or white specks."), "blue"),
    (("Extract", "patches"), ("Split the noisy image into 8 × 8 patches.", "Stride 8 gives 64 patches."), "neutral"),
    (("Encode", "amplitudes"), ("Flatten each patch.", "Save its norm.", "Normalize 64 values into a 6-qubit state."), "purple"),
    (("Apply", "2D QFT"), ("Simulate QFT on the row and column registers.", "Output frequency amplitudes."), "purple"),
    (("Filter", "frequencies"), ("Apply one classical low-pass mask.", "Ideal, Gaussian, or Butterworth."), "amber"),
    (("Apply", "2D IQFT"), ("Save the filtered norm and normalize.", "Simulate IQFT to return to the spatial domain."), "purple"),
    (("Decode", "pixels"), ("Use both saved norms to rescale the real amplitudes.", "Reshape to 8 × 8."), "neutral"),
    (("Reconstruct", "image"), ("Put decoded patches back in position.", "Clip pixels to [0, 1].", "Output denoised image."), "green"),
)
PALETTES = {
    "blue": ("#EDF5FC", "#A4BED6"),
    "neutral": ("#F4F7FA", "#C5D1DE"),
    "purple": ("#F1EEFA", "#B8ADDA"),
    "amber": ("#FCF3E7", "#D8B98F"),
    "green": ("#ECF5EF", "#A9C8B8"),
}
SCALE = 2
WIDTH, HEIGHT = 2030, 470
STROKE, INK, BODY = "#71869B", "#182941", "#35495E"


def px(*coordinates):
    return tuple(round(value * SCALE) for value in coordinates)


def wrap_lines(draw, text, font, max_width):
    line = ""
    for word in text.split():
        candidate = f"{line} {word}" if line else word
        if line and draw.textlength(candidate, font=font) > max_width:
            yield line
            line = word
        else:
            line = candidate
    if line:
        yield line


def render():
    image = Image.new("RGB", px(WIDTH, HEIGHT), "white")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("arialbd.ttf", 47 * SCALE)
    stage_font = ImageFont.truetype("arialbd.ttf", 29 * SCALE)
    body_font = ImageFont.truetype("arial.ttf", 21 * SCALE)
    draw.text(px(25, 24), "QFT image denoising workflow", fill=INK, font=title_font, anchor="lt")

    x0, pitch, width = 25, 222, 202
    top, stage_height = 106, 92
    card_y, card_height = 238, 205
    for i, (heading, paragraphs, palette) in enumerate(STAGES):
        x = x0 + i * pitch
        cx = x + width / 2
        fill, border = PALETTES[palette]
        draw.rounded_rectangle(px(x, top, x + width, top + stage_height), 22,
                               fill=fill, outline=border, width=4)
        for j, line in enumerate(heading):
            draw.text(px(cx, top + 12 + j * 35), line, fill=INK, font=stage_font, anchor="mt")

        if i < len(STAGES) - 1:
            cy = top + stage_height / 2
            target = x + pitch - 1
            draw.line(px(x + width + 1, cy, target, cy), fill=STROKE, width=3)
            draw.polygon([px(target, cy), px(target - 6, cy - 4), px(target - 6, cy + 4)], fill=STROKE)

        draw.line(px(cx, top + stage_height, cx, card_y), fill=STROKE, width=3)
        draw.rounded_rectangle(px(x, card_y, x + width, card_y + card_height), 22,
                               fill="#FFFFFF", outline=border, width=3)
        y = card_y + 13
        for paragraph in paragraphs:
            for line in wrap_lines(draw, paragraph, body_font, (width - 20) * SCALE):
                if draw.textlength(line, font=body_font) > (width - 20) * SCALE:
                    raise ValueError(f"Description line exceeds its card width: {line!r}")
                draw.text(px(x + 10, y), line, fill=BODY, font=body_font, anchor="lt")
                y += 26
            y += 5
        assert y <= card_y + card_height + 4, heading

    output = Path(__file__).resolve().parents[1] / "outputs" / "qft_workflow_with_process_descriptions.png"
    image.save(output, dpi=(300, 300), optimize=True)
    with Image.open(output) as saved:
        assert saved.size == px(WIDTH, HEIGHT)
        saved.verify()
    print(output)


if __name__ == "__main__":
    render()
