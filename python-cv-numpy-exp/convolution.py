import argparse

import numpy as np

from numpy.typing import NDArray

import Ex1Blur

import logging

import time

import cv2

from PIL import Image

from pathlib import Path

#module level logger
logger = logging.getLogger(__name__)

def convolve2d(img: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    if img.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D image, got shape {img.shape}")
    if kernel.ndim != 2:
        raise ValueError(f"Expected 2D kernel, got shape {kernel.shape}")
    if (kernel.size%2 == 0):
        raise ValueError(f"kernel size must be odd, got shape {kernel.shape}")


    flipped_kernel = kernel[::-1, ::-1]
    kh, kw = flipped_kernel.shape
    pad_h, pad_w = kh // 2, kw // 2

    pad_width = (
        ((pad_h, pad_h), (pad_w, pad_w))
        if img.ndim == 2
        else ((pad_h, pad_h), (pad_w, pad_w), (0, 0))
    )

    padded = np.pad(img.astype(np.float64), pad_width, mode="reflect")

    H, W = img.shape[:2]

    out = np.zeros_like(img, dtype=np.float64)

    # Accumulate kernel[i, j] * shifted_slice over kernel offsets
    for i in range(kh):
        for j in range(kw):
            shifted_slice = padded[i : i + H, j : j + W]
            out += flipped_kernel[i, j] * shifted_slice

    return out

def odd_positive(text: str) -> int:
    n = int(text)
    if n < 1 or n % 2 == 0:
        raise argparse.ArgumentTypeError(f"{n} is not a positive odd integer")
    return n

def positive_float(text:str) -> float:
    n = float(text)
    if n <= 0.0:
        raise argparse.ArgumentTypeError(f"{n} is not a positive floating point number")
    return n

def main() -> None:

    logging.basicConfig(level=logging.INFO, format="%(message)s")
    
    parser = argparse.ArgumentParser()

    parser.add_argument("image", type=Path, help="input image")
    parser.add_argument("--sigma", type=positive_float, default=1.0)
    parser.add_argument("--kernel-size", type=odd_positive, default=5)
    parser.add_argument("--out-dir", type=Path, default=Path("Data"))
    args = parser.parse_args()

    test_data:Path = args.out_dir
    output_paths = {tag: test_data / f"test_{tag}.png" for tag in ("grayed", "mag", "edge")}

    img_path: Path = args.image
    with Image.open(img_path) as img:
        rgb: NDArray[np.uint8] = np.asarray(img.convert("RGB"))
        img_gray = Ex1Blur.to_gray_img(rgb).astype(np.float64)
    sigma: float = args.sigma
    kernel_size: int = args.kernel_size

    for k in sorted({kernel_size, 3, 9, 15}):
        k2d = gaussian_kernel(k, sigma)
        t_cur = benchmark(convolve2d, img_gray, k2d)
        t_cv2 = benchmark(cv2.filter2D, img_gray, -1, k2d, None, (-1, -1), 0, cv2.BORDER_REFLECT_101)
        t_sep = benchmark(separable_gaussian_blur, img_gray, k, sigma)
        logger.info(f"k={k:2d} | convolve2d: {t_cur:6.2f} ms | cv2 2D: {t_cv2:5.2f} ms | separable: {t_sep:5.2f} ms")

    gray_u8, mag_u8, edge_u8 = sobel_edge_map(rgb)

    test_data.mkdir(parents=True, exist_ok=True)

    Image.fromarray(gray_u8).save(output_paths["grayed"])
    Image.fromarray(mag_u8).save(output_paths["mag"])
    Image.fromarray(edge_u8).save(output_paths["edge"])




def gaussian_kernel_1d(size: int, sigma: float) -> np.ndarray:
    if size % 2 == 0 or size < 1:
        raise ValueError("size must be a positive odd integer")
    radius = size // 2
    x = np.arange(-radius, radius + 1, dtype=np.float64)
    kernel = np.exp(-0.5 * (x / sigma) ** 2)
    return kernel / np.sum(kernel)


def gaussian_kernel(size: int, sigma: float) -> np.ndarray:
    """Generates a normalized 2D Gaussian kernel via the outer product of 1D kernels."""
    k1d = gaussian_kernel_1d(size, sigma)
    return np.outer(k1d, k1d)


def _convolve_1d_axis(
    image: np.ndarray, kernel_1d: np.ndarray, axis: int, border_mode: str
) -> np.ndarray:
    radius = len(kernel_1d) // 2
    pad_width = [(0, 0)] * image.ndim
    pad_width[axis] = (radius, radius)

    padded = np.pad(image, pad_width, mode=border_mode)
    out = np.zeros_like(image, dtype=np.float64)

    for i, weight in enumerate(kernel_1d):
        slc = [slice(None)] * image.ndim
        slc[axis] = slice(i, i + image.shape[axis])
        out += weight * padded[tuple(slc)]

    return out


def separable_gaussian_blur(
    image: np.ndarray, size: int, sigma: float, border_mode: str = "reflect"
) -> np.ndarray:
    k1d = gaussian_kernel_1d(size, sigma)
    # Pass 1: Convolve horizontally along rows (axis=1)
    temp = _convolve_1d_axis(image, k1d, axis=1, border_mode=border_mode)
    # Pass 2: Convolve vertically along columns (axis=0)
    return _convolve_1d_axis(temp, k1d, axis=0, border_mode=border_mode)


def full_gaussian_blur(
    image: np.ndarray, size: int, sigma: float, border_mode: str = "reflect"
) -> np.ndarray:
    """Applies a full 2D Gaussian kernel in a single pass for comparison."""
    k2d = gaussian_kernel(size, sigma)
    radius = size // 2

    pad_width = [(radius, radius), (radius, radius)]
    if image.ndim == 3:
        pad_width.append((0, 0))

    padded = np.pad(image, pad_width, mode=border_mode)
    out = np.zeros_like(image, dtype=np.float64)

    for i in range(size):
        for j in range(size):
            out += k2d[i, j] * padded[i : i + image.shape[0], j : j + image.shape[1]]

    return out

def sobel_gradients_ix_iy(gray: np.ndarray, ksize: int = 3, border_mode: str = "reflect") -> tuple[np.ndarray, np.ndarray]:
    """Compute unnormalized Sobel x and y gradients."""
    if ksize == 3:
        d = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
        s = np.array([1.0, 2.0, 1.0], dtype=np.float64)
    elif ksize == 5:
        d = np.array([-1.0, -2.0, 0.0, 2.0, 1.0], dtype=np.float64)
        s = np.array([1.0, 4.0, 6.0, 4.0, 1.0], dtype=np.float64)
    elif ksize == 7:
        d = np.array([-1.0, -4.0, -5.0,  0.0, 5.0, 4.0, 1.0], dtype=np.float64)
        s = np.array([1, 6, 15, 20, 15, 6, 1], dtype=np.float64)    
    else:
        raise ValueError(f"Unsupported Sobel ksize: {ksize}")

    # Pass -d so true convolution evaluates I[x+1] - I[x-1]
    Ix = _convolve_1d_axis(gray, s, axis=0, border_mode=border_mode)
    Ix = _convolve_1d_axis(Ix, d, axis=1, border_mode=border_mode)

    Iy = _convolve_1d_axis(gray, s, axis=1, border_mode=border_mode)
    Iy = _convolve_1d_axis(Iy, d, axis=0, border_mode=border_mode)
    return Ix, Iy

def sobel_gradients(
    image: np.ndarray, border_mode: str = "reflect"
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    # Uses separable 1D smoothing [1, 2, 1] and derivative [-1, 0, 1] kernels.
    if image.ndim == 3:
        # Convert RGB to grayscale using standard luminance weights if needed
        image = np.dot(image[..., :3], [0.2989, 0.5870, 0.1140])

        image = image.astype(np.float64)

    # 1D components of the 3x3 Sobel kernels:
    # Gx = [[1], [2], [1]] @ [[-1, 0, 1]]
    # Gy = [[-1], [0], [1]] @ [[1, 2, 1]]
    smooth = np.array([1.0, 2.0, 1.0], dtype=np.float64)
    deriv = np.array([-1.0, 0.0, 1.0], dtype=np.float64)

    gx = _convolve_1d_axis(image, smooth, axis=0, border_mode=border_mode)
    gx = _convolve_1d_axis(gx, deriv, axis=1, border_mode=border_mode)

    gy = _convolve_1d_axis(image, smooth, axis=1, border_mode=border_mode)
    gy = _convolve_1d_axis(gy, deriv, axis=0, border_mode=border_mode)

    # Gradient magnitude and orientation
    magnitude = np.hypot(gx, gy)  # Equivalent to np.sqrt(gx**2 + gy**2)
    angle = np.arctan2(gy, gx)

    return gx, gy, magnitude, angle


def sobel_edge_map(
    img: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Generates a binary edge map from an input image using Sobel + Otsu.
    Returns: (gray_uint8, mag_scaled_uint8, edge_map_uint8)
    """
    # 1. Convert RGB to grayscale
    gray = Ex1Blur.to_gray_img(img)
    gray_uint8 = np.clip(gray, 0, 255).astype(np.uint8)

    # 2. Compute Sobel gradients & magnitude
    Gx, Gy, mag, angle = sobel_gradients(gray)
    logger = logging.getLogger(__name__)
    logger.info("Sobel magnitude: max=%.1f mean=%.2f", mag.max(), mag.mean())

    # 3. Scale magnitude to uint8
    # JUSTIFICATION: We use min-max normalization instead of clipping.
    # Sobel magnitudes routinely exceed 255 (up to ~1442). Clipping saturates all
    # moderate-to-strong edges at 255, flattening the upper tail of the histogram
    # and skewing Otsu's threshold downward (introducing noise). Normalization
    # preserves relative gradient contrast across the full 0-255 dynamic range.
    max_mag = mag.max()
    if max_mag == 0:
        # Handle constant/flat images explicitly to avoid 0/0 division
        # and guarantee zero false edges.
        mag_scaled = np.zeros_like(mag, dtype=np.uint8)
        edge_map = np.zeros_like(mag, dtype=np.uint8)
        return gray_uint8, mag_scaled, edge_map

    mag_scaled = ((mag / max_mag) * 255.0).astype(np.uint8)
    # 4. Threshold using Otsu's method
    thresh = Ex1Blur.otsu_thresh(mag_scaled)
    edge_map = np.where(mag_scaled > thresh, 255, 0).astype(np.uint8)

    return gray_uint8, mag_scaled, edge_map

def benchmark(fn, *args, repeats: int = 7) -> float:
    fn(*args)  # Warm-up run
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn(*args)
        times.append(time.perf_counter() - t0)
    return float(np.median(times) * 1000)


if __name__ == "__main__":
    main()
