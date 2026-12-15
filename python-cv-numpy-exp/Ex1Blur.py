from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image


@dataclass
class BoxBlurProcessor:
    kernel_size: int

    def __post_init__(self) -> None:
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ValueError("kernel_size must be a positive odd integer.")

    def blur(self, image: NDArray[np.uint8 | np.floating]) -> NDArray[np.float64]:
        radius: int = self.kernel_size // 2
        img_float: NDArray[np.float64] = image.astype(np.float64)

        # 1. Reflect-pad the input image so edge pixels have full n x n neighborhoods
        pad_width = (
            ((radius, radius), (radius, radius))
            if image.ndim == 2
            else ((radius, radius), (radius, radius), (0, 0))
        )
        padded_img: NDArray[np.float64] = np.pad(img_float, pad_width, mode="reflect")

        # 2. Compute the integral image (shape becomes H + 2*radius + 1, W + 2*radius + 1)
        zero_padded = np.pad(
            padded_img,
            ((1, 0), (1, 0)) if image.ndim == 2 else ((1, 0), (1, 0), (0, 0)),
            mode="constant",
            constant_values=0.0,
        )
        integral: NDArray[np.float64] = np.cumsum(
            np.cumsum(zero_padded, axis=0), axis=1
        )

        # 3. Extract the four corners for every n x n window simultaneously
        k: int = self.kernel_size
        # Bottom-right (D)
        br = integral[k:, k:]
        # Top-right (B)
        tr = integral[:-k, k:]
        # Bottom-left (C)
        bl = integral[k:, :-k]
        # Top-left (A)
        tl = integral[:-k, :-k]

        # 4. Compute window sums and divide by kernel area
        window_sums: NDArray[np.float64] = br - tr - bl + tl
        blurred: NDArray[np.float64] = window_sums / (k * k)

        return blurred


def otsu_thresh(img_gray: NDArray[np.uint8]) -> int:
    histogram: np.ndarray[np.uint8] = np.bincount(img_gray.flatten(), minlength=256)

    # 1. Compute probabilities for each intensity level (0 to 255)
    total_pixels = histogram.sum()
    prob = histogram / total_pixels

    # 2. Compute cumulative sums (class weights) and cumulative means
    omega = np.cumsum(prob)
    mu = np.cumsum(prob * np.arange(256))
    mu_total = mu[-1]

    # 3. Compute between-class variance for all thresholds simultaneously
    # Use np.errstate to safely ignore division by zero at the histogram boundaries
    with np.errstate(divide="ignore", invalid="ignore"):
        sigma_b_squared = (mu_total * omega - mu) ** 2 / (omega * (1.0 - omega))

    # 4. Find the threshold that maximizes between-class variance
    otsu_threshold = np.nanargmax(sigma_b_squared)

    return int(otsu_threshold)


def to_gray_img(img: NDArray[np.uint8]) -> NDArray[np.uint8]:
    # 2. Convert to a mutable NumPy array
    img_array: NDArray[np.uint8] = np.array(img)


    weights_array = [0.2126, 0.7152, 0.0722]

    img_gray = np.dot(img_array[..., :3], weights_array).astype(np.uint8)

    return img_gray


def main() -> None:
    # 1. Open the image file
    test_data = Path(__file__).parent / "Data"
    with Image.open(test_data / "test1.jpg") as img:
        rgb: NDArray[np.uint8] = np.asarray(img.convert("RGB"))

    output_paths = {tag: test_data / f"test_{tag}.png" for tag in ("gray", "binary", "blur")}
    img_gray = to_gray_img(rgb)

    Image.fromarray(img_gray).save(output_paths["gray"])

    print("img_gray", img_gray.shape)

    otsu_threshold: int = otsu_thresh(img_gray)

    binary_img = (img_gray > otsu_threshold).astype(np.uint8) * 255

    Image.fromarray(binary_img).save(output_paths["binary"])

    processor = BoxBlurProcessor(kernel_size=9)
    result: NDArray[np.float64] = processor.blur(binary_img)

    resultuint8 = np.rint(result).astype(np.uint8)
    Image.fromarray(resultuint8).save(output_paths["blur"])


if __name__ == "__main__":
    main()
