import cv2

import numpy as np

import pytest

import convolution

import time

@pytest.fixture
def sample_images():
    """Provides reproducible 2D grayscale and 3D RGB float64 test images."""
    rng = np.random.default_rng(42)
    return {
        "gray_small": rng.uniform(0, 255, size=(16, 20)).astype(np.float64),
        "rgb_square": rng.uniform(0, 255, size=(32, 32, 3)).astype(np.float64),
        "constant": np.full((12, 12), 128.0, dtype=np.float64),
    }


@pytest.mark.parametrize("size", [1, 3, 5, 11])
@pytest.mark.parametrize("sigma", [0.5, 1.0, 2.5])
def test_gaussian_kernel_1d_properties(size: int, sigma: float):
    k1d = convolution.gaussian_kernel_1d(size, sigma)

    assert k1d.shape == (size,)
    assert k1d.dtype == np.float64
    #must sum to 1.0
    assert np.isclose(np.sum(k1d), 1.0, atol=1e-12)
    #must be symmetric around center
    assert np.allclose(k1d, k1d[::-1], atol=1e-12)
    # Center element must be the maximum
    assert np.argmax(k1d) == size // 2

@pytest.mark.parametrize("invalid_size", [0, -3, 2, 4, 10])
def test_gaussian_kernel_invalid_size_raises(invalid_size):
    with pytest.raises(ValueError, match="size must be a positive odd integer"):
        convolution.gaussian_kernel_1d(invalid_size, sigma=1.0)

@pytest.mark.parametrize("size, sigma", [(3, 0.8), (5, 1.2), (7, 2.0)])
def test_gaussian_kernel_2d_properties(size, sigma):
    k2d = convolution.gaussian_kernel(size, sigma)

    assert k2d.shape == (size, size)
    assert np.isclose(np.sum(k2d), 1.0, atol=1e-12)
  # Symmetric along both axes and transpose
    assert np.allclose(k2d, k2d.T, atol=1e-12)
    assert np.allclose(k2d, np.flip(k2d), atol=1e-12)    

@pytest.mark.parametrize("img_key", ["gray_small", "rgb_square"])
@pytest.mark.parametrize("size, sigma", [(3, 0.8), (5, 1.2), (7, 2.5)])
@pytest.mark.parametrize("np_mode, cv_mode", 
                         [
                            ("reflect", cv2.BORDER_REFLECT_101),
                            ("symmetric", cv2.BORDER_REFLECT),
                            ("edge", cv2.BORDER_REPLICATE),
                            ("constant", cv2.BORDER_CONSTANT),
                         ],)
def test_gaussian_blur_equivalence(sample_images, img_key, size, sigma, np_mode, cv_mode):
    img = sample_images[img_key]

    res_sep = convolution.separable_gaussian_blur(img, size, sigma, border_mode=np_mode)
    res_2d = convolution.full_gaussian_blur(img, size, sigma, border_mode=np_mode)
    res_cv2 = cv2.GaussianBlur(
      img, (size, size), sigmaX=sigma, sigmaY=sigma, borderType=cv_mode
  )

    assert res_sep.shape == img.shape
    assert np.allclose(res_sep, res_2d, atol=1e-12)
    assert np.allclose(res_sep, res_cv2, atol=1e-12)


# --- 3. Sobel Gradients Tests ---

@pytest.mark.parametrize(
      "np_mode, cv_mode",
      [
         ("reflect", cv2.BORDER_REFLECT_101),
         ("symmetric", cv2.BORDER_REFLECT),
         ("edge", cv2.BORDER_REPLICATE),
      ],
)
def test_sobel_matches_opencv(sample_images, np_mode, cv_mode):
    gray = sample_images["gray_small"]

    gx, gy, mag, angle = convolution.sobel_gradients(gray, border_mode=np_mode)

    cv_gx = cv2.Sobel(gray, cv2.CV_64F, dx=1, dy=0, ksize=3, borderType=cv_mode)
    cv_gy = cv2.Sobel(gray, cv2.CV_64F, dx=0, dy=1, ksize=3, borderType=cv_mode)
    expected_mag = np.hypot(cv_gx, cv_gy)
    expected_angle = np.arctan2(cv_gy, cv_gx)

    assert np.allclose(gx, cv_gx, atol=1e-12)
    assert np.allclose(gy, cv_gy, atol=1e-12)
    assert np.allclose(mag, expected_mag, atol=1e-12)
    assert np.allclose(angle, expected_angle, atol=1e-12)


def test_sobel_constant_image_zero_gradients(sample_images):
    constant = sample_images["constant"]
    gx, gy, mag, angle = convolution.sobel_gradients(constant, border_mode="reflect")

    assert np.allclose(gx, 0.0, atol=1e-12)
    assert np.allclose(gy, 0.0, atol=1e-12)
    assert np.allclose(mag, 0.0, atol=1e-12)


@pytest.mark.parametrize("axis, expected_angle",
                         [
                            ("vertical_edge", 0.0),
                            ("horizontal_edge", np.pi/2)
                         ],
                         )
def test_sobel_synthetic_step_edges(axis, expected_angle):
    img = np.zeros((10, 10), dtype=np.float64)
    if axis == "vertical_edge":
        img[:, 5:] = 255.0
    else:
        img[5:, :] = 255.0

    gx, gy, mag, angle = convolution.sobel_gradients(img, border_mode="edge")

  # Inspect the interior peak along the step boundary (index 4 and 5)
    if axis == "vertical_edge":
        assert np.all(gx[:, 4:6] > 0)
        assert np.allclose(gy, 0.0, atol=1e-12)
        assert np.allclose(angle[:, 4:6], expected_angle, atol=1e-12)
    else:
        assert np.all(gy[4:6, :] > 0)
        assert np.allclose(gx, 0.0, atol=1e-12)
        assert np.allclose(angle[4:6, :], expected_angle, atol=1e-12)


def test_sobel_rgb_input_reduces_to_2d(sample_images):
    rgb = sample_images["rgb_square"]
    gx, gy, mag, angle = convolution.sobel_gradients(rgb)

    assert gx.shape == rgb.shape[:2]
    assert gy.shape == rgb.shape[:2]
    assert mag.shape == rgb.shape[:2]
    assert angle.shape == rgb.shape[:2]    

@pytest.mark.parametrize("img_key", ["gray_small", "rgb_square"])
@pytest.mark.parametrize("size, sigma", [(3, 0.8), (5, 1.2), (7, 2.5)])
def test_convolve2d_matches_opencv(sample_images, img_key, size, sigma):
    img = sample_images[img_key]
    K = convolution.gaussian_kernel(size, sigma)
    expected = cv2.filter2D(img, cv2.CV_64F, K[::-1, ::-1].copy(), borderType=cv2.BORDER_REFLECT_101)
    np.testing.assert_allclose(convolution.convolve2d(img, K), expected, atol=1e-9)


@pytest.mark.parametrize("shape", [(2, 2), (4, 4), (3, 4), (4, 3), (6, 6)])
def test_convolve2d_rejects_even_kernel(sample_images, shape):
    with pytest.raises(ValueError, match="must be odd"):
        convolution.convolve2d(sample_images["gray_small"], np.ones(shape))


ASYMMETRIC_KERNEL = np.array([[1.0, 2.0, 0.0],
                              [-1.0, 0.0, 1.0],
                              [0.5, -0.5, 2.0]])


@pytest.mark.parametrize("img_key", ["gray_small", "rgb_square"])
def test_convolve2d_flips_kernel(sample_images, img_key):
    img = sample_images[img_key]
    expected = cv2.filter2D(
        img, cv2.CV_64F, ASYMMETRIC_KERNEL[::-1, ::-1].copy(),   # flip it for OpenCV
        borderType=cv2.BORDER_REFLECT_101,
    )
    np.testing.assert_allclose(
        convolution.convolve2d(img, ASYMMETRIC_KERNEL), expected, rtol=0, atol=1e-9
    )        

# --- Tests for sobel_edge_map ---

def test_constant_flat_image_returns_zeros():
    """Flat images have max_mag == 0; should return all-zero maps without NaN/div-by-zero."""
    flat_img = np.full((64, 64, 3), 128, dtype=np.uint8)

    gray_u8, mag_u8, edge_u8 = convolution.sobel_edge_map(flat_img)

    assert gray_u8.shape == (64, 64)
    assert gray_u8.dtype == np.uint8
    assert np.all(gray_u8 == 128)

    assert mag_u8.shape == (64, 64)
    assert mag_u8.dtype == np.uint8
    assert np.all(mag_u8 == 0)

    assert edge_u8.shape == (64, 64)
    assert edge_u8.dtype == np.uint8
    assert np.all(edge_u8 == 0)


def test_vertical_step_edge_detected():
    """A sharp vertical step edge should produce a strong vertical response in the center."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[:, 32:] = 255  # Left half black (0), right half white (255)

    gray_u8, mag_u8, edge_u8 = convolution.sobel_edge_map(img)

    # Output validation
    assert gray_u8.dtype == np.uint8
    assert mag_u8.dtype == np.uint8
    assert edge_u8.dtype == np.uint8
    assert set(np.unique(edge_u8)).issubset({0, 255})

    # Edge must be detected along the vertical boundary (columns 31 and 32)
    assert mag_u8.max() == 255
    assert np.any(edge_u8[:, 31:33] == 255)

    # Far left and far right regions must remain edge-free
    assert np.all(edge_u8[:, :25] == 0)
    assert np.all(edge_u8[:, 40:] == 0)


def test_horizontal_step_edge_detected():
    """A sharp horizontal step edge should produce a strong horizontal response."""
    img = np.zeros((64, 64, 3), dtype=np.uint8)
    img[32:, :] = 255

    _, mag_u8, edge_u8 = convolution.sobel_edge_map(img)

    assert mag_u8.max() == 255
    assert np.any(edge_u8[31:33, :] == 255)
    assert np.all(edge_u8[:25, :] == 0)
    assert np.all(edge_u8[40:, :] == 0)


# --- Tests for benchmark ---

def test_warmup_plus_repeats_call_count():
    """Function must be called exactly 1 (warm-up) + repeats times."""
    call_count = 0

    def dummy_fn(x, y=1):
        nonlocal call_count
        call_count += 1
        return x + y

    convolution.benchmark(dummy_fn, 10, 5, repeats=5)
    assert call_count == 6  # 1 warm-up + 5 timed repeats


def test_returns_positive_float_milliseconds():
    """Benchmark should return a positive float in milliseconds matching sleep duration."""
    sleep_sec = 0.005  # 5 ms

    elapsed_ms = convolution.benchmark(time.sleep, sleep_sec, repeats=5)

    assert isinstance(elapsed_ms, float)
    assert elapsed_ms >= 4.0  # Allow minor OS scheduler jitter, should be ~5 ms


def test_median_rejects_single_outlier():
    """Using median should ignore a single slow spike during timed runs."""
    durations = iter([0.050, 0.002, 0.002, 0.020, 0.002, 0.002])  # 1st is warm-up, 4th is outlier

    def variable_sleep():
        time.sleep(next(durations))

    elapsed_ms = convolution.benchmark(variable_sleep, repeats=5)

    # Median of [2ms, 2ms, 20ms, 2ms, 2ms] should be ~2ms, well below the 20ms outlier
    assert elapsed_ms < 10.0

def _structured_rgb() -> np.ndarray:
    rng = np.random.default_rng(7)
    img = np.full((96, 128), 40.0)
    img[10:50, 10:60] = 220.0      # strong edge
    img[55:90, 70:120] = 110.0     # medium edge
    img[20:40, 80:110] = 70.0      # weak edge
    img += rng.normal(0, 4, img.shape)
    return np.repeat(np.clip(img, 0, 255).astype(np.uint8)[..., None], 3, axis=2)

def test_edge_map_matches_opencv_reference():
    gray, mag_u8, edge = convolution.sobel_edge_map(_structured_rgb())
    g = gray.astype(np.float64)
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3, borderType=cv2.BORDER_REFLECT_101)
    mag = np.hypot(gx, gy)
    exp_mag = ((mag / mag.max()) * 255.0).astype(np.uint8)
    t, _ = cv2.threshold(exp_mag, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    np.testing.assert_array_equal(mag_u8, exp_mag)
    np.testing.assert_array_equal(edge, np.where(exp_mag > t, 255, 0).astype(np.uint8))

def test_benchmark_median_with_fake_clock(monkeypatch):
    readings = iter([0.0, 0.002, 1.0, 1.002, 2.0, 2.050, 3.0, 3.002, 4.0, 4.002])
    monkeypatch.setattr(convolution.time, "perf_counter", lambda: next(readings))
    assert convolution.benchmark(lambda: None, repeats=5) == pytest.approx(2.0)    