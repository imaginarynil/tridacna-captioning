#!/usr/bin/env python3
"""Find the dominant colors of an image with k-means clustering.

Pixels are clustered in CIELAB space, where distance matches perceived color
difference better than in RGB. Optionally, only the mantle pixels are used:
their mask comes from the YOLO segmentation model (--model best.pt).
Each color also gets a plain name such as "dark purple" (--lang en or id).

Examples:
    python scripts/dominant_color.py image.jpg
    python scripts/dominant_color.py image.jpg -k 3 --model best.pt --save palette.png
    python scripts/dominant_color.py image.jpg --model best.pt --lang id
"""

import argparse
import colorsys
import math
import sys
from pathlib import Path

import cv2
import numpy as np

MAX_PIXELS = 50_000

# (upper HSV hue limit in degrees, base color name)
HUES = [(15, "red"), (50, "orange"), (70, "yellow"), (165, "green"), (195, "teal"),
        (255, "blue"), (315, "purple"), (345, "pink"), (360, "red")]

BASE_NAMES = {
    "en": {"black": "black", "white": "white", "gray": "gray", "red": "red", "pink": "pink",
           "orange": "orange", "brown": "brown", "yellow": "yellow", "olive": "olive", "green": "green",
           "teal": "teal", "turquoise": "turquoise", "blue": "blue", "purple": "purple"},
    "id": {"black": "hitam", "white": "putih", "gray": "abu-abu", "red": "merah", "pink": "merah muda",
           "orange": "oranye", "brown": "cokelat", "yellow": "kuning", "olive": "hijau zaitun", "green": "hijau",
           "teal": "toska", "turquoise": "toska", "blue": "biru", "purple": "ungu"},
}
MODIFIER_NAMES = {
    "en": {"dark": "dark", "light": "light", "grayish": "grayish"},
    "id": {"dark": "tua", "light": "muda", "grayish": "keabu-abuan"},
}

def dominant_colors(image_bgr, k=5, mask=None, seed=0):
    pixels = image_bgr.reshape(-1, 3)
    if mask is not None:
        pixels = pixels[mask.reshape(-1) > 0]
    if len(pixels) == 0:
        raise ValueError("no pixels to cluster (empty mask?)")

    rng = np.random.default_rng(seed)
    if len(pixels) > MAX_PIXELS:
        pixels = pixels[rng.choice(len(pixels), MAX_PIXELS, replace=False)]

    lab = cv2.cvtColor(pixels.reshape(-1, 1, 3).astype(np.float32) / 255, cv2.COLOR_BGR2Lab)
    lab = lab.reshape(-1, 3)

    k = min(k, len(np.unique(pixels, axis=0)))
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.1)
    _, labels, centers = cv2.kmeans(lab, k, None, criteria, 5, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.ravel(), minlength=k)
    rgb = cv2.cvtColor(centers.reshape(-1, 1, 3), cv2.COLOR_Lab2RGB).reshape(-1, 3)
    rgb = np.clip(np.rint(rgb * 255), 0, 255).astype(int)

    order = np.argsort(-counts)
    return [(tuple(int(c) for c in rgb[i]), counts[i] / counts.sum()) for i in order]


def mantle_mask(image_path, model, conf=0.25):
    result = model.predict(str(image_path), conf=conf, verbose=False)[0]
    if result.masks is None:
        return None
    h, w = result.orig_shape
    mask = np.zeros((h, w), np.uint8)
    for polygon in result.masks.xy:
        if len(polygon):
            cv2.fillPoly(mask, [np.rint(polygon).astype(np.int32)], 255)
    return mask if mask.any() else None


def classify_color(rgb):
    # hue from HSV; lightness and chroma from CIELAB, closer to what the eye sees
    hue, sat, val = colorsys.rgb_to_hsv(*(c / 255 for c in rgb))
    hue *= 360
    lightness, a, b = (float(x) for x in cv2.cvtColor(np.float32([[rgb]]) / 255, cv2.COLOR_RGB2Lab)[0, 0])
    chroma = math.hypot(a, b)

    if chroma < 12 or (lightness < 10 and chroma < 20):
        if lightness < 18:
            return "black", []
        if lightness < 40:
            return "gray", ["dark"]
        if lightness < 65:
            return "gray", []
        if lightness < 88:
            return "gray", ["light"]
        return "white", []

    base = next(name for limit, name in HUES if hue < limit)
    dark = lightness < 30 and val < 0.6
    light = not dark and lightness > 55 and sat < 0.6
    grayish = not dark and chroma < 30 and sat < 0.5 and val < 0.85

    if base == "orange" and (lightness < 50 or chroma < 40):
        base, grayish = "brown", False  # brown is a dark or dull orange
    elif base == "yellow" and lightness < 60:
        base = "olive"
    elif base == "red" and light:
        base = "pink"
    elif base == "teal" and lightness > 70:
        base = "turquoise"
    if base == "pink":
        light = False  # pink is already light: no "light pink"

    modifiers = [m for m, on in (("dark", dark), ("light", light), ("grayish", grayish)) if on]
    return base, modifiers


def color_name(rgb, lang="en"):
    base, modifiers = classify_color(rgb)
    base = BASE_NAMES[lang][base]
    modifiers = [MODIFIER_NAMES[lang][m] for m in modifiers]
    words = [base, *modifiers] if lang == "id" else [*modifiers, base]
    return " ".join(words)


def bright_mask(image_bgr, min_lightness):
    lightness = cv2.cvtColor(image_bgr.astype(np.float32) / 255, cv2.COLOR_BGR2Lab)[:, :, 0]
    return np.where(lightness >= min_lightness, 255, 0).astype(np.uint8)


def to_hex(rgb):
    return "#{:02X}{:02X}{:02X}".format(*rgb)


def palette_image(colors, width=600, height=100):
    bar = np.zeros((height, width, 3), np.uint8)
    x = 0
    for i, (rgb, fraction) in enumerate(colors):
        x_end = width if i == len(colors) - 1 else x + round(fraction * width)
        bar[:, x:x_end] = rgb[::-1]  # RGB -> BGR for OpenCV
        x = x_end
    return bar


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path, help="image file(s)")
    parser.add_argument("-k", type=int, default=5, help="number of colors (default: 5)")
    parser.add_argument("--model", type=Path, help="YOLO segmentation model; if given, only mantle pixels are used")
    parser.add_argument("--conf", type=float, default=0.25, help="model confidence threshold (default: 0.25)")
    parser.add_argument("--save", type=Path, help="save a palette image here (with several images: a folder)")
    parser.add_argument("--lang", choices=sorted(BASE_NAMES), default="en", help="language of color names (default: en)")
    parser.add_argument("--min-lightness", type=float, default=0,
                        help="ignore pixels darker than this CIELAB lightness, 0-100, e.g. shadows (default: 0, off)")
    args = parser.parse_args()

    model = None
    if args.model:
        from ultralytics import YOLO 
        model = YOLO(str(args.model))

    failed = False
    for path in args.images:
        image = cv2.imread(str(path))
        if image is None:
            print(f"{path}: cannot read image", file=sys.stderr)
            failed = True
            continue

        mask = None
        if model is not None:
            mask = mantle_mask(path, model, args.conf)
            if mask is None:
                print(f"{path}: no mantle found, skipped", file=sys.stderr)
                failed = True
                continue

        area = f"mantle, {np.count_nonzero(mask) / mask.size:.0%} of image" if mask is not None else "whole image"
        if args.min_lightness > 0:
            region = mask if mask is not None else np.full(image.shape[:2], 255, np.uint8)
            mask = cv2.bitwise_and(region, bright_mask(image, args.min_lightness))
            if not mask.any():
                print(f"{path}: every pixel is darker than {args.min_lightness:g}, skipped", file=sys.stderr)
                failed = True
                continue
            dark = 1 - np.count_nonzero(mask) / np.count_nonzero(region)
            area += f"; {dark:.0%} darker than {args.min_lightness:g} ignored"

        colors = dominant_colors(image, args.k, mask)
        print(f"{path} ({area})")
        totals = {}
        for i, (rgb, fraction) in enumerate(colors, 1):
            name = color_name(rgb, args.lang)
            totals[name] = totals.get(name, 0) + fraction
            print(f"  {i}. {to_hex(rgb)}  rgb{rgb!s:<16} {fraction:6.1%}  {name}")
        by_name = sorted(totals.items(), key=lambda item: -item[1])
        print("  by name: " + ", ".join(f"{name} {fraction:.0%}" for name, fraction in by_name))

        if args.save:
            out = args.save
            if len(args.images) > 1:
                out.mkdir(parents=True, exist_ok=True)
                out = out / f"{path.stem}_palette.png"
            cv2.imwrite(str(out), palette_image(colors))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
