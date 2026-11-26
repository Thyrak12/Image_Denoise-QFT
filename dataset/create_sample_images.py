"""
Script: create_sample_images.py
Generates clean reference test images for the project dataset.
"""

import os
import numpy as np
from PIL import Image, ImageDraw


def generate_geometric_pattern(size=(256, 256)) -> Image.Image:
    """Create an image with circles, rectangles, and diagonal lines."""
    img = Image.new("L", size, color=240)
    draw = ImageDraw.Draw(img)
    
    # Outer dark border
    draw.rectangle([10, 10, size[0] - 10, size[1] - 10], outline=30, width=4)
    
    # Concentric circles in center
    cx, cy = size[0] // 2, size[1] // 2
    for r in [80, 55, 30, 10]:
        fill_color = 50 if (r // 20) % 2 == 0 else 180
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], outline=20, fill=fill_color, width=2)
        
    # High frequency stripes in bottom left
    for x in range(20, 90, 8):
        draw.line([x, 150, x, 220], fill=0, width=3)
        
    # Low frequency smooth box in top right
    draw.rectangle([160, 30, 220, 90], fill=120, outline=0, width=2)
    
    return img


def generate_gradient_image(size=(256, 256)) -> Image.Image:
    """Create a smooth 2D gradient test pattern."""
    x = np.linspace(0, 255, size[0], dtype=np.uint8)
    y = np.linspace(0, 255, size[1], dtype=np.uint8)
    xx, yy = np.meshgrid(x, y)
    arr = ((xx.astype(np.float32) + yy.astype(np.float32)) / 2.0).astype(np.uint8)
    return Image.fromarray(arr, mode="L")


def generate_checkerboard(size=(256, 256), block_size=32) -> Image.Image:
    """Create a standard checkerboard pattern with high contrast edges."""
    rows, cols = size
    arr = np.zeros(size, dtype=np.uint8)
    for i in range(0, rows, block_size):
        for j in range(0, cols, block_size):
            if ((i // block_size) + (j // block_size)) % 2 == 0:
                arr[i:i + block_size, j:j + block_size] = 255
    return Image.fromarray(arr, mode="L")


def main():
    target_dir = os.path.join(os.path.dirname(__file__), "images")
    os.makedirs(target_dir, exist_ok=True)
    
    patterns = {
        "geometric_test.png": generate_geometric_pattern(),
        "gradient_test.png": generate_gradient_image(),
        "checkerboard_test.png": generate_checkerboard()
    }
    
    for filename, img in patterns.items():
        out_path = os.path.join(target_dir, filename)
        img.save(out_path)
        print(f"Generated sample image: {out_path} ({img.size})")


if __name__ == "__main__":
    main()
