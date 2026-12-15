import argparse

import cv2

import logging

from pathlib import Path

import numpy as np

from numpy.typing import NDArray

from numpy.lib.stride_tricks import sliding_window_view

import convolution

import Ex1Blur

import time

from PIL import Image, ImageDraw


def harris_response(
    gray: np.ndarray,
    k: float = 0.04,
    window: str = "box",
    block_size: int = 3,
    ksize: int = 3,
    sigma: float = 1.0,
) -> np.ndarray:
    """Compute the Harris corner response map R = det(M) - k * trace(M)^2."""
    if gray.ndim != 2:
        raise ValueError("Expected a 2D grayscale image.")

    is_uint8 = gray.dtype == np.uint8
    img = gray.astype(np.float64)

    Ix, Iy = convolution.sobel_gradients_ix_iy(img, ksize, border_mode="reflect")

    # Match OpenCV's gradient scaling convention
    i_max = 255.0 if is_uint8 else 1.0
    scale = 1.0 / (block_size * (1 << (ksize - 1)) * i_max)
    Ix = Ix * scale
    Iy = Iy * scale

    Ixx = Ix * Ix
    Iyy = Iy * Iy
    Ixy = Ix * Iy

    if window == "box":
        box_kernel = np.ones((block_size, block_size), dtype=np.float64)
        # print("block size, share of box_kernel", block_size, box_kernel.shape)
        Sxx = convolution.convolve2d(Ixx, box_kernel)
        Syy = convolution.convolve2d(Iyy, box_kernel)
        Sxy = convolution.convolve2d(Ixy, box_kernel)
    elif window == "gaussian":
        Sxx = convolution.separable_gaussian_blur(Ixx, ksize, sigma=sigma)
        Syy = convolution.separable_gaussian_blur(Iyy, ksize, sigma=sigma)
        Sxy = convolution.separable_gaussian_blur(Ixy, ksize, sigma=sigma)
    else:
        raise ValueError(f"window must be 'box' or 'gaussian', got {window!r}")

    det_m = Sxx * Syy - Sxy * Sxy
    trace_m = Sxx + Syy
    return det_m - k * (trace_m**2)


import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


def non_max_suppression(
    response: np.ndarray,
    radius: int = 3,
    rel_threshold: float = 0.01,
) -> np.ndarray:
    """Vectorized 2D non-maximum suppression returning (N, 2) (row, col) sorted by response."""
    if response.size == 0:
        return np.empty((0, 2), dtype=np.int64)

    max_val = float(np.max(response))
    if max_val <= 0.0:
        return np.empty((0, 2), dtype=np.int64)

    thresh = rel_threshold * max_val
    H, W = response.shape
    win = 2 * radius + 1

    # 1. Separable 2D maximum: O(win) instead of O(win^2)
    pad_h = np.pad(
        response, ((0, 0), (radius, radius)), mode="constant", constant_values=-np.inf
    )
    max_h = sliding_window_view(pad_h, win, axis=1).max(axis=-1)

    pad_v = np.pad(
        max_h, ((radius, radius), (0, 0)), mode="constant", constant_values=-np.inf
    )
    local_max = sliding_window_view(pad_v, win, axis=0).max(axis=-1)

    is_peak = (response == local_max) & (response > thresh)
    if not np.any(is_peak):
        return np.empty((0, 2), dtype=np.int64)

    # 2. Zero-copy plateau tie-break (split into "rows above" and "same row left")
    padded_peaks = np.pad(is_peak, radius, mode="constant", constant_values=False)
    windows = sliding_window_view(padded_peaks, (win, win))  # Shape: (H, W, win, win)

    has_earlier_above = np.any(windows[:, :, :radius, :], axis=(-2, -1))
    has_earlier_left = np.any(windows[:, :, radius, :radius], axis=-1)

    rows, cols = np.nonzero(is_peak & ~(has_earlier_above | has_earlier_left))
    order = np.argsort(-response[rows, cols])
    return np.column_stack((rows[order], cols[order]))


def main() -> None:

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser()

    parser.add_argument("image", type=Path, help="input image")
    parser.add_argument("--window", type=str, default="box")
    parser.add_argument("--k", type=convolution.positive_float, default=0.04)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--markerradius", type=int, default=5)
    parser.add_argument("--rel-threshold", type=float, default=0.05)
    parser.add_argument("--out-dir", type=Path, default=Path("Data"))
    args = parser.parse_args()

    img_path: Path = args.image
    with Image.open(img_path) as img:
        rgb: NDArray[np.uint8] = np.asarray(img.convert("RGB"))
        img_gray = Ex1Blur.to_gray_img(rgb).astype(np.float32)

    test_data: Path = args.out_dir

    test_data.mkdir(parents=True, exist_ok=True)

    corners_path: Path = test_data / "corners.png"

    t0 = time.perf_counter()
    R_ours: np.ndarray = harris_response(
        img_gray, args.k, window=args.window, block_size=3, ksize=3
    )
    t1 = time.perf_counter()
    pts = non_max_suppression(R_ours, args.radius, args.rel_threshold)
    logger.info("Point count after NMS: %d", pts.shape[0])
    t2 = time.perf_counter()
    R_cv = cv2.cornerHarris(
        img_gray, blockSize=3, ksize=3, k=0.04, borderType=cv2.BORDER_REFLECT101
    )
    t3 = time.perf_counter()

    canvas = Image.fromarray(rgb)  # a copy of the photo
    draw = ImageDraw.Draw(canvas)
    m_rad: int = args.markerradius
    for r, c in pts:
        draw.ellipse(
            (c - m_rad, r - m_rad, c + m_rad, r + m_rad), outline=(255, 0, 0), width=2
        )
    canvas.save(test_data / "corners_overlay.png")

    etime1 = t1 - t0
    etime2 = t3 - t2
    logger.info(
        f"Time of harris_response {etime1:.4f}, Timefor cv2.cornerHarris {etime2:.4f}"
    )


if __name__ == "__main__":
    main()
