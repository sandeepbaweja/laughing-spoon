import cv2

import Ex1Blur

import numpy as np

import pytest


@pytest.mark.parametrize("k", [1, 3, 9, 15])
def test_blur_matches_opencv(k):
    img = np.random.default_rng(0).integers(0, 256, (60, 80, 3), dtype=np.uint8)
    expected = cv2.blur(
        img.astype(np.float64), (k, k)
    )  # float in, float out: no rounding
    np.testing.assert_allclose(
        Ex1Blur.BoxBlurProcessor(k).blur(img), expected, atol=1e-9
    )

@pytest.mark.parametrize("seed", range(5))
def test_otsu_matches_opencv(seed):
    g = np.random.default_rng(seed).integers(0, 256, (60, 80), dtype=np.uint8)
    ret, _ = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    assert Ex1Blur.otsu_thresh(g) == int(ret)

def test_blur_2d_matches_opencv():
    g = np.random.default_rng(0).integers(0, 256, (60, 80), dtype=np.uint8)
    np.testing.assert_allclose(Ex1Blur.BoxBlurProcessor(5).blur(g),
                               cv2.blur(g.astype(np.float64), (5, 5)), atol=1e-9)

def test_even_kernel_rejected():
    with pytest.raises(ValueError):
        Ex1Blur.BoxBlurProcessor(4)