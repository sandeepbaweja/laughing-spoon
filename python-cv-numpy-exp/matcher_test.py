import numpy as np
import cv2
import logging
import pytest
import matcher
import features

logger = logging.getLogger(__name__)

def make_textured_image(
    h: int = 160, w: int = 160, seed: int = 42
) -> np.ndarray:
    """Create a smooth, non-repetitive image with rich corners and gradients."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)

    img = (
        60.0
        + 40.0 * np.sin(xx / 9.0) * np.cos(yy / 11.0)
        + 35.0 * np.sin((xx + yy) / 17.0)
        + 80.0 * np.exp(-((xx - 75.0) ** 2 + (yy - 85.0) ** 2) / (2.0 * 18.0**2))
    )

    for _ in range(25):
        cx, cy = rng.uniform(20, w - 20), rng.uniform(20, h - 20)
        amp = rng.uniform(-45.0, 45.0)
        sigma = rng.uniform(5.0, 12.0)
        img += amp * np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * sigma**2))

    return np.clip(img, 0, 255).astype(np.float64)


def make_checkerboard(
    h: int = 160, w: int = 160, square_size: int = 16
) -> np.ndarray:
    """Create a periodic checkerboard where corners repeat identically."""
    yy, xx = np.indices((h, w))
    board = ((yy // square_size) + (xx // square_size)) % 2
    return (board * 200.0 + 25.0).astype(np.float64)


@pytest.fixture
def sample_keypoints() -> np.ndarray:
    """Interior keypoints in (y, x) format respecting border_margin >= 16."""
    ys = np.arange(35, 125, 18)
    xs = np.arange(35, 125, 18)
    grid_y, grid_x = np.meshgrid(ys, xs, indexing="ij")
    return np.column_stack([grid_y.ravel(), grid_x.ravel()])


@pytest.fixture
def brief_pairs() -> tuple[np.ndarray, np.ndarray]:
    return matcher.sample_brief_pairs(patch_size=31, n_bits=256, sigma=None, seed=42)

# ---------------------------------------------------------------------------
# 1. Determinism & Output Shape
# ---------------------------------------------------------------------------


def test_determinism_and_shape(sample_keypoints):
    img = make_textured_image()
    n_kps = len(sample_keypoints)
    n_bits = 256

    pt1_a, pt2_a = matcher.sample_brief_pairs(patch_size=31, n_bits=256, sigma=None, seed=123)
    pt1_b, pt2_b = matcher.sample_brief_pairs(patch_size=31, n_bits=256, sigma=None, seed=123)
    pt1_diff, pt2_diff = matcher.sample_brief_pairs(patch_size=31, n_bits=256, sigma=None, seed=999)

    desc1 = matcher.compute_brief_descriptors(img, sample_keypoints, pt1_a, pt2_a)
    desc2 = matcher.compute_brief_descriptors(img, sample_keypoints, pt1_b, pt2_b)
    desc_diff = matcher.compute_brief_descriptors(img, sample_keypoints, pt1_diff, pt2_diff)

    assert desc1.shape == (n_kps, n_bits // 8)
    assert desc1.dtype == np.uint8
    np.testing.assert_array_equal(desc1, desc2)
    assert not np.array_equal(desc1, desc_diff)

    # Empty keypoints edge case
    empty_desc = matcher.compute_brief_descriptors(
        img, np.empty((0, 2), dtype=np.intp), pt1_a, pt2_a
    )
    assert empty_desc.shape == (0, n_bits // 8)
    assert empty_desc.dtype == np.uint8


# ---------------------------------------------------------------------------
# 2. Self-Matching Identity & Zero Distance
# ---------------------------------------------------------------------------


def test_self_match_is_identity(sample_keypoints, brief_pairs):
    img = make_textured_image()
    pt1, pt2 = brief_pairs
    desc = matcher.compute_brief_descriptors(img, sample_keypoints, pt1, pt2)

    # Adjust `match_brief_descriptors` if your matcher has a different name
    matches = matcher.match_descriptors(desc, desc, ratio_thresh=0.8)

    assert len(matches.query_idx) == len(sample_keypoints)
    np.testing.assert_array_equal(matches.query_idx, np.arange(len(sample_keypoints)))
    np.testing.assert_array_equal(matches.train_idx, np.arange(len(sample_keypoints)))
    np.testing.assert_array_equal(matches.best_dist, np.zeros(len(sample_keypoints)))


# ---------------------------------------------------------------------------
# 3. Pure Translation / Shift Equivariance
# ---------------------------------------------------------------------------


def test_pure_shift_constant_displacement(sample_keypoints, brief_pairs):
    dy, dx = 12, -9
    pt1, pt2 = brief_pairs

    # Extra outer margin ensures internal Gaussian blur borders never touch patches
    base_img = make_textured_image(h=220, w=220)
    img1 = base_img[40:180, 40:180]
    img2 = base_img[40 + dy : 180 + dy, 40 + dx : 180 + dx]

    kps1 = sample_keypoints
    kps2 = kps1 - np.array([dy, dx])

    # Shuffle kps2 so the matcher must solve actual correspondence
    rng = np.random.default_rng(7)
    perm = rng.permutation(len(kps2))
    kps2_shuffled = kps2[perm]

    desc1 = matcher.compute_brief_descriptors(img1, kps1, pt1, pt2)
    desc2 = matcher.compute_brief_descriptors(img2, kps2_shuffled, pt1, pt2)

    matches = matcher.match_descriptors(desc1, desc2, ratio_thresh=0.8)

    assert len(matches.query_idx) == len(kps1)
    matched_pts1 = kps1[matches.query_idx]
    matched_pts2 = kps2_shuffled[matches.train_idx]

    displacements = matched_pts2 - matched_pts1
    expected_disp = np.tile(np.array([-dy, -dx]), (len(displacements), 1))
    np.testing.assert_array_equal(displacements, expected_disp)


# ---------------------------------------------------------------------------
# 4. Gain & Offset Photometric Invariance (0.7 * I + 20)
# ---------------------------------------------------------------------------


def test_gain_and_offset_invariance(sample_keypoints, brief_pairs):
    img = make_textured_image()
    img_transformed = 0.7 * img + 20.0
    pt1, pt2 = brief_pairs

    desc_orig = matcher.compute_brief_descriptors(img, sample_keypoints, pt1, pt2)
    desc_trans = matcher.compute_brief_descriptors(img_transformed, sample_keypoints, pt1, pt2)

    # Linear blur + positive gain/offset preserves all val1 < val2 inequalities
    np.testing.assert_array_equal(desc_orig, desc_trans)


# ---------------------------------------------------------------------------
# 5. Repetitive Checkerboard Rejected by Lowe's Ratio Test
# ---------------------------------------------------------------------------


def test_checkerboard_ratio_test_rejects_ambiguous_matches(brief_pairs):
    board = make_checkerboard(h=160, w=160, square_size=16)
    pt1, pt2 = brief_pairs

    # Interior checkerboard corners (multiples of 16, >= 16px from borders)
    coords = [32, 48, 64, 80, 96, 112]
    grid_y, grid_x = np.meshgrid(coords, coords, indexing="ij")
    kps = np.column_stack([grid_y.ravel(), grid_x.ravel()])

    desc = matcher.compute_brief_descriptors(board, kps, pt1, pt2)
    matches = matcher.match_descriptors(desc, desc, ratio_thresh=0.8)

    # Every corner produces an identical descriptor (best_dist == second_dist == 0),
    # so the ratio test must reject all ambiguous matches.
    assert len(matches.query_idx) == 0

    board[50, 50] = 255.0
    kps = np.vstack([kps, [50, 50]])                 # make the bright spot a keypoint too
    desc = matcher.compute_brief_descriptors(board, kps, pt1, pt2)

    _, inverse, counts = np.unique(desc, axis=0, return_inverse=True, return_counts=True)
    is_dup = counts[inverse.ravel()] > 1             # descriptor shared with at least one other keypoint
    assert is_dup.any() and (~is_dup).any()          # both groups exist, otherwise the test is vacuous

    m = matcher.match_descriptors(desc, desc, ratio_thresh=0.8)
    np.testing.assert_array_equal(np.sort(m.query_idx), np.flatnonzero(~is_dup))
    np.testing.assert_array_equal(m.query_idx, m.train_idx)

# ---------------------------------------------------------------------------
# 6. Mutation Checks (Must Fail When Coordinates Are Swapped or Bit Order Flipped)
# ---------------------------------------------------------------------------

def _run_core_behavioral_assertions(compute_fn):
    """Core suite checking shift correspondence and big-endian bit-packing order."""
    dy, dx = 10, 14
    pt1, pt2 = matcher.sample_brief_pairs(patch_size=31, n_bits=256, sigma=None, seed=42)

    base_img = make_textured_image(h=220, w=220)
    img1 = base_img[40:180, 40:180]
    img2 = base_img[40 + dy : 180 + dy, 40 + dx : 180 + dx]

    ys = np.arange(40, 115, 20)
    xs = np.arange(40, 115, 20)
    gy, gx = np.meshgrid(ys, xs, indexing="ij")
    kps1 = np.column_stack([gy.ravel(), gx.ravel()])
    kps2 = kps1 - np.array([dy, dx])

    d1 = compute_fn(img1, kps1, pt1, pt2)
    d2 = compute_fn(img2, kps2, pt1, pt2)

    # 1) Shift correspondence check (catches (y, x) -> (x, y) swap)
    matches = matcher.match_descriptors(d1, d2, ratio_thresh=0.8)
    assert len(matches.query_idx) == len(kps1)
    np.testing.assert_array_equal(matches.query_idx, matches.train_idx)
    np.testing.assert_array_equal(matches.best_dist, 0)

    # 2) Bit-order contract check (catches bitorder="little")
    # Build a horizontal ramp image where intensity strictly increases with x
    ramp_img = np.broadcast_to(np.arange(64, dtype=np.float64), (64, 64)).copy()
    kp = np.array([[32, 32]], dtype=np.intp)

    # 8-bit test: only bit 0 has x1 < x2 (val1 < val2 -> 1); bits 1..7 have x1 > x2 (0)
    test_pt1 = np.array([[0, -5]] + [[0, 5]] * 7, dtype=np.intp)
    test_pt2 = np.array([[0, 5]] + [[0, -5]] * 7, dtype=np.intp)

    packed = compute_fn(ramp_img, kp, test_pt1, test_pt2)
    # In bitorder="big", bit 0 is MSB: [1, 0, 0, 0, 0, 0, 0, 0] -> 0b10000000 = 128
    # (In bitorder="little", bit 0 is LSB -> 0b00000001 = 1, which fails this check)
    assert packed[0, 0] == 128



def test_mutations_break_suite():
    """Mutants swapping (y, x) or flipping bitorder='little' must fail."""

    def mutant_xy_swap(image, keypoints_yx, pt1, pt2, **kwargs):
        # Bug: swaps keypoint (y, x) -> (x, y)
        return matcher.compute_brief_descriptors(image, keypoints_yx[:, ::-1], pt1, pt2, **kwargs)

    def mutant_little_endian_bits(image, keypoints_yx, pt1, pt2, **kwargs):
        # Bug: packs bits with bitorder="little" instead of "big"
        packed_big = matcher.compute_brief_descriptors(image, keypoints_yx, pt1, pt2, **kwargs)
        bits = np.unpackbits(packed_big, axis=1, bitorder="big")
        return np.packbits(bits, axis=1, bitorder="little")

    # Intact implementation passes
    _run_core_behavioral_assertions(matcher.compute_brief_descriptors)

        # Both mutants fail
    with pytest.raises(AssertionError):
        _run_core_behavioral_assertions(mutant_xy_swap)

    with pytest.raises(AssertionError):
        _run_core_behavioral_assertions(mutant_little_endian_bits)

def test_hamming_compare_cv2(seed: int=42):
    rng = np.random.default_rng(seed)
    desc_1 = rng.uniform(0, 256, size=(60, 32)).astype(np.uint8)
    desc_2 = rng.uniform(0, 256, size=(80, 32)).astype(np.uint8)
    my_hdm = matcher.hamming_distance_matrix(desc_1, desc_2, 7)
    np_train_idx = np.argmin(my_hdm, axis=1)
    np_distances = my_hdm[np.arange(len(desc_1)), np_train_idx]    
    bfmch = cv2.BFMatcher(cv2.NORM_HAMMING)
    cv_matches = bfmch.match(desc_1, desc_2)
    cv_distances = np.array([m.distance for m in cv_matches])
    np.testing.assert_array_equal(np_distances, cv_distances)

def flip(desc: np.ndarray, n: int) -> np.ndarray:
    bits = np.unpackbits(desc)
    bits[:n] ^= 1
    return np.packbits(bits)

def test_mutual_check(size: int=32, seed: int=42):
    rng = np.random.default_rng(seed)
    desc = rng.integers(0, 256, size, dtype=np.uint8)
    t0 = desc
    t1 = flip(desc, 100)
    q0 = flip(desc, 2)
    q1 = flip(desc, 10)

    desc1 = np.stack([q0, q1])
    desc2 = np.stack([t0, t1])

    on  = matcher.match_descriptors(desc1, desc2, ratio_thresh=0.8, mutual=True)
    off = matcher.match_descriptors(desc1, desc2, ratio_thresh=0.8, mutual=False)

    assert on.query_idx.tolist()  == [0]       # q1 rejected: t0 prefers q0
    assert off.query_idx.tolist() == [0, 1]    # without the check, both claim t0
    assert on.train_idx.tolist()  == [0]

def test_select_harris_keypoints():
    R   = np.zeros((100, 100))
    pts = np.array([[5, 50], [16, 50], [50, 50], [60, 60], [83, 50], [84, 50], [95, 50]])
    R[tuple(pts.T)] = [9, 6, 8, 7, 5, 4, 3]
    output = matcher.select_harris_keypoints(R, pts, 7)
    assert output.shape == (4,2)
    excluded = [[5,50], [84, 50], [95, 50]]
    mask = ~np.any(np.all(pts[:, None] == output, axis=-1), axis=-1)
    #logger.info(pts[mask])
    np.testing.assert_array_equal(excluded, pts[mask])

def test_blur_makes_descriptors_robust_to_noise(sample_keypoints, brief_pairs):
    pt1, pt2 = brief_pairs
    img = make_textured_image()
    noisy = img + np.random.default_rng(0).normal(0.0, 5.0, img.shape)

    d_clean = matcher.compute_brief_descriptors(img,   sample_keypoints, pt1, pt2)
    d_noisy = matcher.compute_brief_descriptors(noisy, sample_keypoints, pt1, pt2)

    bits_changed = np.unpackbits(d_clean ^ d_noisy, axis=1).sum(axis=1)   # per keypoint, out of 256
    assert bits_changed.mean() < 10   

def make_noise_texture(h=256, w=256, seed=0, sigma=2.5):
    rng = np.random.default_rng(seed)
    n = cv2.GaussianBlur(rng.normal(size=(h, w)), (0, 0), sigma)
    return 255 * (n - n.min()) / (n.max() - n.min())

IMG_SIZE = 256

def make_transforms(w: int, h: int) -> dict[str, np.ndarray]:
    trans = np.array([[1, 0, 5], [0, 1, 4], [0, 0, 1]], dtype=np.float64)
    scale_shift = np.array([[0.9, 0, 0], [0, 0.9, 5], [0, 0, 1]], dtype=np.float64)
    src = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    dst = np.float32([[w * .01, h * .02], [.95 * w, .03 * h],
                      [.94 * w, .94 * h], [.05 * w, .96 * h]])
    return {"trans": trans, "scale_shift": scale_shift,
            "persp": cv2.getPerspectiveTransform(src, dst)}

TRANSFORMS = make_transforms(IMG_SIZE, IMG_SIZE)


@pytest.mark.parametrize("transform", TRANSFORMS.values(), ids=TRANSFORMS.keys())
def test_end_to_end(transform):
    img = make_noise_texture(IMG_SIZE, IMG_SIZE)
    warped = cv2.warpPerspective(img, transform, img.shape[::-1], borderMode=cv2.BORDER_REPLICATE)

    f1 = matcher.detect_and_describe(img,    n_points=150, radius=3, rel_threshold=0.001, k=0.04)
    f2 = matcher.detect_and_describe(warped, n_points=150, radius=3, rel_threshold=0.001, k=0.04)

    result = matcher.match_descriptors(f1.descriptors, f2.descriptors)
    n, precision, _ = matcher.evaluate_matches(result, f1.points, f2.points, transform)

    assert n > len(f1.points) / 2
    assert precision > 0.9     

