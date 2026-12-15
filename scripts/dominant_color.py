#!/usr/bin/env python3
"""Find the dominant colors of an image with k-means clustering.

Pixels are clustered in CIELAB space, where distance matches perceived color
difference better than in RGB. Optionally, only the mantle pixels are used:
their mask comes from the YOLO segmentation model (--model best.pt).

Examples:
    python scripts/dominant_color.py image.jpg
    python scripts/dominant_color.py image.jpg -k 3 --model best.pt --save palette.png
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

MAX_PIXELS = 50_000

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

        colors = dominant_colors(image, args.k, mask)
        area = f"mantle, {np.count_nonzero(mask) / mask.size:.0%} of image" if mask is not None else "whole image"
        print(f"{path} ({area})")
        for i, (rgb, fraction) in enumerate(colors, 1):
            print(f"  {i}. {to_hex(rgb)}  rgb{rgb!s:<16} {fraction:6.1%}")

        if args.save:
            out = args.save
            if len(args.images) > 1:
                out.mkdir(parents=True, exist_ok=True)
                out = out / f"{path.stem}_palette.png"
            cv2.imwrite(str(out), palette_image(colors))

    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
