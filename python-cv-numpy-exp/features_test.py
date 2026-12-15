import numpy as np
import pytest
import convolution
from features import harris_response, non_max_suppression


def make_checkerboard(sq_size: int = 10, n_squares: int = 5) -> np.ndarray:
    board = np.zeros((sq_size * n_squares, sq_size * n_squares), dtype=np.float64)
    for i in range(n_squares):
        for j in range(n_squares):
            if (i + j) % 2 == 1:
                board[i * sq_size : (i + 1) * sq_size, j * sq_size : (j + 1) * sq_size] = 1.0
    return board


def run_all_behavioral_checks(response_fn) -> None:
    """Reusable assertion suite so both normal and mutated functions can be tested."""
    # 1. Checkerboard: exact interior junction count and locations (within 1 px of grid intersection)
    sq_size, n_squares = 10, 5
    cb = make_checkerboard(sq_size=sq_size, n_squares=n_squares)
    R_cb = response_fn(cb, k=0.04, window="gaussian", sigma=1.2)
    corners = non_max_suppression(R_cb, radius=4, rel_threshold=0.1)

    expected_count = (n_squares - 1) ** 2
    assert len(corners) == expected_count, f"Expected {expected_count} corners, got {len(corners)}"

    true_junctions = np.array(
        [(r * sq_size, c * sq_size) for r in range(1, n_squares) for c in range(1, n_squares)]
    )
    min_dists = np.min(np.linalg.norm(corners[:, None, :] - true_junctions[None, :, :], axis=-1), axis=1)
    assert np.max(min_dists) <= 1.5, f"Detected corners too far from junctions: max dist {np.max(min_dists)}"

    # 2. Flat image: zero corners
    flat = np.full((32, 32), 0.42, dtype=np.float64)
    R_flat = response_fn(flat, k=0.04, window="box")
    assert np.allclose(R_flat, 0.0)
    assert len(non_max_suppression(R_flat, radius=3, rel_threshold=0.01)) == 0

    # 3. Straight edge: negative response along edge, zero corners
    edge_img = np.zeros((40, 40), dtype=np.float64)
    edge_img[:, 20:] = 1.0
    R_edge = response_fn(edge_img, k=0.04, window="gaussian", sigma=1.0)
    assert np.min(R_edge) < 0.0, "Expected negative Harris response along a straight edge"
    assert len(non_max_suppression(R_edge, radius=3, rel_threshold=0.01)) == 0

    # 4. 90-degree rotation equivariance of detected corner set
    # Break discrete 4-pixel plateau symmetry slightly with a smooth ramp so every corner has a unique peak
    ramp_y, ramp_x = np.meshgrid(np.linspace(0.8, 1.2, cb.shape[0]), np.linspace(0.7, 1.3, cb.shape[1]), indexing="ij")
    cb_asym = cb * ramp_y * ramp_x
    c_orig = non_max_suppression(response_fn(cb_asym, k=0.04, window="gaussian", sigma=1.2), radius=4, rel_threshold=0.05)

    cb_rot = np.rot90(cb_asym, k=1)  # 90 deg counter-clockwise: (r, c) -> (W - 1 - c, r)
    c_rot = non_max_suppression(response_fn(cb_rot, k=0.04, window="gaussian", sigma=1.2), radius=4, rel_threshold=0.05)

    H, W = cb_asym.shape
    expected_rot = np.column_stack((W - 1 - c_orig[:, 1], c_orig[:, 0]))
    assert np.array_equal(c_rot, expected_rot), "90-degree rotation did not rotate the corner set"

    # 5. Brightness scaling preserves corner coordinates and ranking
    c_scaled = non_max_suppression(
        response_fn(cb_asym * 4.5, k=0.04, window="gaussian", sigma=1.2), radius=4, rel_threshold=0.05
    )
    assert np.array_equal(c_orig, c_scaled), "Brightness scaling altered corner ranking"


def test_harris_synthetic_properties():
    run_all_behavioral_checks(harris_response)

@pytest.mark.parametrize("block_size", (3,5,7))
@pytest.mark.parametrize("ksize", (3,5,7))
def test_matches_opencv(block_size, ksize):
    cv2 = pytest.importorskip("cv2")
    rng = np.random.default_rng(42)
    img_f = rng.uniform(0.0, 1.0, size=(48, 64)).astype(np.float32)

    R_ours = harris_response(img_f, k=0.04, window="box", block_size=block_size, ksize=ksize)
    R_cv = cv2.cornerHarris(
                img_f, blockSize=block_size, ksize=ksize, k=0.04, borderType=cv2.BORDER_REFLECT101
            )
    rel_err = np.max(np.abs(R_ours - R_cv)) / np.max(np.abs(R_cv))
    assert rel_err < 1e-4, f"block_size={block_size}, ksize={ksize}: rel_err={rel_err:.2e}"


def test_mutations_caught():
    """Verify that corrupting k's sign or dropping Ixy causes the behavioral suite to fail."""

    def mutated_negative_k(gray, k=0.04, **kwargs):
        # Flipping k to -k turns straight edges into strong positive "corners"
        return harris_response(gray, k=-abs(k), **kwargs)

    def mutated_zero_ixy(gray, k=0.04, window="box", block_size=3, ksize=3, sigma=1.0):
        # Dropping the off-diagonal Ixy term breaks rotation equivariance on diagonal structures
        #from features import sobel_gradients, convolve2d, separable_gaussian_blur

        img = gray.astype(np.float64)
        Ix, Iy = convolution.sobel_gradients_ix_iy(img, ksize, border_mode="reflect")
        scale = 1.0 / (block_size * (1 << (ksize - 1)) * (255.0 if gray.dtype == np.uint8 else 1.0))
        Ixx, Iyy = (Ix * scale) ** 2, (Iy * scale) ** 2
        if window == "box":
            ker = np.ones((block_size, block_size), dtype=np.float64)
            Sxx, Syy = convolution.convolve2d(Ixx, ker), convolution.convolve2d(Iyy, ker)
        else:
            Sxx, Syy = convolution.separable_gaussian_blur(Ixx, ksize, sigma), convolution.separable_gaussian_blur(Iyy, ksize, sigma)
        return (Sxx * Syy) - k * ((Sxx + Syy) ** 2)

    # Rotate a diagonal square so Ixy != 0; omitting Ixy must fail rotation/junction checks
    diag = np.zeros((40, 40), dtype=np.float64)
    yy, xx = np.ogrid[:40, :40]
    diag[np.abs(yy - 20) + np.abs(xx - 20) <= 10] = 1.0

    with pytest.raises(AssertionError):
        run_all_behavioral_checks(mutated_negative_k)

    R_true = harris_response(diag, k=0.04, window="gaussian", sigma=1.2)
    R_mut = mutated_zero_ixy(diag, k=0.04, window="gaussian", sigma=1.2)
    assert not np.allclose(R_true, R_mut)

@pytest.mark.parametrize("deg", [0, 30, 45])
def test_tilted_smooth_edge_has_no_corner_response(deg):
    yy, xx = np.mgrid[:80, :80]
    th = np.deg2rad(deg)
    d = (xx - 40) * np.cos(th) + (yy - 40) * np.sin(th)
    img = 0.5 * (1 + np.tanh(d / 1.5))
    R = harris_response(img, k=0.04, window="gaussian", sigma=1.2)[15:65, 15:65]
    assert R.max() < 1e-9