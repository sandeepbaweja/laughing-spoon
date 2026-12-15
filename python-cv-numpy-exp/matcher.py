from __future__ import annotations
import argparse
import cv2


from dataclasses import dataclass
from functools import partial
from pathlib import Path
import numpy as np
from numpy.typing import NDArray

import convolution
import Ex1Blur
import features
import logging
from PIL import Image
import math
import time



# Precompute 256-entry uint8 popcount lookup table for NumPy versions without np.bitwise_count
_POPCOUNT_LUT = (
    np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1)
    .sum(axis=1)
    .astype(np.uint8)
)

@dataclass(frozen=True)
class Features:
    points: NDArray[np.int64]            # (N,2) (row, col)
    descriptors: NDArray[np.uint8]       # (N,32)

@dataclass
class MatchResult:
    """Container for filtered feature matches."""

    query_idx: np.ndarray  # (K,) indices into keypoints_1
    train_idx: np.ndarray  # (K,) indices into keypoints_2
    best_dist: np.ndarray  # (K,) Hamming distances to best match
    second_dist: np.ndarray  # (K,) Hamming distances to second-best match
    ratio: np.ndarray  # (K,) best_dist / second_dist


def select_harris_keypoints(
    harris_response: np.ndarray,
    keypoints_yx: np.ndarray,
    top_n: int,
    border_margin: int = 16,
    min_response: float | None = None,
) -> np.ndarray:
    """Filter post-NMS keypoints by border margin, rank by Harris score, and keep top N.

    Args:
        harris_response: 2D corner response map of shape (H, W).
        keypoints_yx: array-like of shape (N, 2) in (y, x) order after non-maximum
            suppression.
        top_n: Maximum number of keypoints to keep.
        border_margin: Minimum distance in pixels from any image edge (default 16).
        min_response: Optional threshold; only points strictly greater than this are kept.

    Returns:
        selected_yx: intp array of shape (K, 2) with (y, x) coordinates sorted by
            descending Harris response.
    """
    resp = np.asarray(harris_response)
    if resp.ndim != 2:
        raise ValueError(f"Expected 2D Harris response map, got shape {resp.shape}")
    if top_n < 0:
        raise ValueError(f"top_n must be non-negative, got {top_n}")
    if border_margin < 0:
        raise ValueError(f"border_margin must be non-negative, got {border_margin}")

    kps = np.asarray(keypoints_yx, dtype=np.intp)
    if kps.size == 0:
        return np.empty((0, 2), dtype=np.intp)
    if kps.ndim != 2 or kps.shape[1] != 2:
        raise ValueError(f"Expected keypoints_yx of shape (N, 2), got {kps.shape}")

    H, W = resp.shape
    if top_n == 0 or H <= 2 * border_margin or W <= 2 * border_margin:
        return np.empty((0, 2), dtype=np.intp)

    ys = kps[:, 0]
    xs = kps[:, 1]

    # Exclude points within `border_margin` pixels of any border (and outside image bounds)
    keep = (
        (ys >= border_margin)
        & (ys < H - border_margin)
        & (xs >= border_margin)
        & (xs < W - border_margin)
    )
    ys_valid = ys[keep]
    xs_valid = xs[keep]
    if ys_valid.size == 0:
        return np.empty((0, 2), dtype=np.intp)

    scores = resp[ys_valid, xs_valid]
    if min_response is not None:
        above = scores > min_response
        ys_valid = ys_valid[above]
        xs_valid = xs_valid[above]
        scores = scores[above]
        if ys_valid.size == 0:
            return np.empty((0, 2), dtype=np.intp)

    order = np.argsort(-scores, kind="mergesort")[:top_n]
    return np.column_stack((ys_valid[order], xs_valid[order])).astype(np.intp)

def sample_brief_pairs(
    patch_size: int = 31,
    n_bits: int = 256,
    sigma: float | None = None,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Sample `n_bits` point pairs inside a square patch in (dy, dx) order.

    Returns:
        pt1: intp array of shape (n_bits, 2) -> (dy1, dx1)
        pt2: intp array of shape (n_bits, 2) -> (dy2, dx2)
    """
    if patch_size % 2 == 0:
        raise ValueError("patch_size must be odd so the patch has a symmetric center.")
    if n_bits % 8 != 0:
        raise ValueError("n_bits must be a multiple of 8 for byte packing.")
    if sigma is None:
        sigma = patch_size / 5.0  # 6.2 for a 31x31 patch

    half = (
        patch_size // 2
    )  # 15 for a 31x31 patch; with 16-px border, y/x stay in [1, H-2]/[1, W-2]
    rng = np.random.default_rng(seed)

    raw_pairs = rng.normal(loc=0.0, scale=sigma, size=(n_bits, 2, 2))
    clipped = np.rint(raw_pairs).clip(-half, half).astype(np.intp)

    pt1 = clipped[:, 0, :]  # (256, 2) -> (dy1, dx1)
    pt2 = clipped[:, 1, :]  # (256, 2) -> (dy2, dx2)
    return pt1, pt2


def compute_brief_descriptors(
    image: np.ndarray,
    keypoints_yx: np.ndarray,
    pt1: np.ndarray,
    pt2: np.ndarray,
    blur_sigma: float = 2.0,
    size: int | None = None,
) -> np.ndarray:
    """Compute (N, 32) uint8 BRIEF descriptors for all keypoints via fancy indexing.

    Assumes `keypoints_yx` already respects image/patch bounds (for example from
    `select_harris_keypoints` with `border_margin=16` on a 31x31 patch).
    """

    if size is None:
        size = 2 * math.ceil(3 * blur_sigma) + 1
    blurred = convolution.full_gaussian_blur(image, size, sigma=blur_sigma)
    H, W = blurred.shape

    kps = np.asarray(keypoints_yx, dtype=np.intp)
    n_bits = pt1.shape[0]
    if kps.size == 0:
        return np.empty((0, n_bits // 8), dtype=np.uint8)
    if kps.ndim != 2 or kps.shape[1] != 2:
        raise ValueError(f"Expected keypoints_yx of shape (N, 2), got {kps.shape}")

    y = kps[:, 0]  # (N,)
    x = kps[:, 1]  # (N,)

    # Broadcast (N, 1) keypoint coordinates with (1, B) offsets -> (N, B)
    y1 = y[:, None] + pt1[:, 0][None, :]
    x1 = x[:, None] + pt1[:, 1][None, :]
    y2 = y[:, None] + pt2[:, 0][None, :]
    x2 = x[:, None] + pt2[:, 1][None, :]

    if not np.all(
        (y1 >= 0)
        & (y1 < H)
        & (x1 >= 0)
        & (x1 < W)
        & (y2 >= 0)
        & (y2 < H)
        & (x2 >= 0)
        & (x2 < W)
    ):
        raise ValueError(
            "One or more keypoints sample outside image bounds. "
            "Use border_margin >= patch_size // 2 + 1 (16 for 31x31 patches)."
        )

    val1 = blurred[y1, x1]  # (N, 256)
    val2 = blurred[y2, x2]  # (N, 256)

    bits = (val1 < val2).astype(np.uint8)
    # bitorder="big" matches OpenCV's bit layout for NORM_HAMMING
    return np.packbits(bits, axis=1, bitorder="big")


def _popcount_uint8(arr: np.ndarray) -> np.ndarray:
    """Count set bits per uint8 element using np.bitwise_count or a 256-entry LUT."""
    bitwise_count = getattr(np, "bitwise_count", None)
    if bitwise_count is not None:
        return bitwise_count(arr)
    return _POPCOUNT_LUT[arr]


def hamming_distance_matrix(
    desc1: np.ndarray,
    desc2: np.ndarray,
    chunk_size: int = 256,
) -> np.ndarray:
    """Compute exact (N1, N2) Hamming distances in chunks to bound peak memory.

    XOR intermediate per chunk has shape (chunk, N2, 32) uint8.
    """
    d1 = np.asarray(desc1, dtype=np.uint8)
    d2 = np.asarray(desc2, dtype=np.uint8)
    if d1.ndim != 2 or d2.ndim != 2 or d1.shape[1] != d2.shape[1]:
        raise ValueError(f"Incompatible descriptor shapes: {d1.shape} and {d2.shape}")
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")

    n1 = d1.shape[0]
    n2 = d2.shape[0]
    dists = np.empty((n1, n2), dtype=np.int32)
    if n1 == 0 or n2 == 0:
        return dists

    for start in range(0, n1, chunk_size):
        end = min(start + chunk_size, n1)
        # (C, 1, 32) ^ (1, N2, 32) -> (C, N2, 32)
        xor_chunk = d1[start:end, None, :] ^ d2[None, :, :]
        dists[start:end] = _popcount_uint8(xor_chunk).sum(axis=2, dtype=np.int32)

    return dists


def match_descriptors(
    desc1: np.ndarray,
    desc2: np.ndarray,
    ratio_thresh: float = 0.8,
    chunk_size: int = 256,
    mutual: bool = True,
) -> MatchResult:
    """Match descriptors using chunked Hamming distance, ratio test, and mutual check."""
    d1 = np.asarray(desc1, dtype=np.uint8)
    d2 = np.asarray(desc2, dtype=np.uint8)
    n1, n2 = d1.shape[0], d2.shape[0]

    empty = MatchResult(
        query_idx=np.empty((0,), dtype=np.intp),
        train_idx=np.empty((0,), dtype=np.intp),
        best_dist=np.empty((0,), dtype=np.int32),
        second_dist=np.empty((0,), dtype=np.int32),
        ratio=np.empty((0,), dtype=np.float64),
    )
    if n1 == 0 or n2 < 2:
        return empty

    dists = hamming_distance_matrix(d1, d2, chunk_size=chunk_size)

    # Best and second-best match along axis=1 (for each descriptor in desc1 -> desc2)
    top2_1to2 = np.argpartition(dists, kth=1, axis=1)[:, :2]
    row_idx = np.arange(n1)
    d_a = dists[row_idx, top2_1to2[:, 0]]
    d_b = dists[row_idx, top2_1to2[:, 1]]
    swap_1to2 = d_b < d_a
    best_1to2 = np.where(swap_1to2, top2_1to2[:, 1], top2_1to2[:, 0])
    best_dist = np.minimum(d_a, d_b)
    second_dist = np.maximum(d_a, d_b)

    with np.errstate(divide="ignore", invalid="ignore"):
        ratios = np.where(
            second_dist > 0,
            best_dist / second_dist,
            np.where(best_dist == 0, 0.0, np.inf),
        )

    keep = best_dist < ratio_thresh * second_dist
    #keep = ratios < ratio_thresh

    if mutual:
        # Best match along axis=0 (for each descriptor in desc2 -> desc1)
        best_2to1 = np.argmin(dists, axis=0)
        q_candidates = np.flatnonzero(keep)
        t_candidates = best_1to2[q_candidates]
        is_mutual = best_2to1[t_candidates] == q_candidates
        q_idx = q_candidates[is_mutual]
        t_idx = t_candidates[is_mutual]
    else:
        q_idx = np.flatnonzero(keep)
        t_idx = best_1to2[q_idx]

    return MatchResult(
        query_idx=q_idx,
        train_idx=t_idx,
        best_dist=best_dist[q_idx],
        second_dist=second_dist[q_idx],
        ratio=ratios[q_idx],
    )

def detect_and_describe(gray: np.ndarray, n_points:int=800, radius:int=5, rel_threshold:float=0.001,
                        pairs=None, k:float=0.02, window:str = "box") -> Features:
    R = features.harris_response(gray, k, window, block_size=3, ksize=3)
    pts = select_harris_keypoints(R, features.non_max_suppression(R, radius, rel_threshold), n_points)
    pt1, pt2 = sample_brief_pairs() if pairs is None else pairs
    return Features(points=pts, descriptors=compute_brief_descriptors(gray, pts, pt1, pt2))

def apply_transform(img: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    # Multiply points by transpose of transformation matrix
    transformed_h = img @ matrix.T
    #print(transformed_h.shape)
    # Perspective divide: normalize by the w (3rd) coordinate
    w = transformed_h[:, 2:3]
    return transformed_h[:, :2] / w

def evaluate_matches(result: MatchResult, qpts: np.ndarray, tpts: np.ndarray, transform: np.ndarray=None)-> tuple[int, float, float]:
    q_pts: np.ndarray = qpts[result.query_idx]
    q_pts_swp = q_pts[:, ::-1]  # swap columns y,x (row, col)  to x,y
    t_pts: np.ndarray = tpts[result.train_idx]
    t_pts = t_pts[:, ::-1]      # swap columns y,x (row, col)  to x,y
    ones = np.ones((q_pts_swp.shape[0], 1))
    pts_h = np.hstack([q_pts_swp, ones])    # horizontally stack a column of 1s homogenous coordinates for apply_stansform

    if transform is None:
        transform=np.Identity(3)

    trans1 = apply_transform(pts_h, transform)
            #print(pts_h.shape, trans1.shape, t_pts.shape)
    
    n_matches = len(q_pts)

    error = trans1 - t_pts
    err = np.linalg.norm(error, axis=1)        # per-match distance in pixels
    precision = np.mean(err <= 3)              # fraction of matches that are correct
    median_err = np.median(err)
    return n_matches, precision, median_err

def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    logger = logging.getLogger(__name__)

    parser = argparse.ArgumentParser()

    parser.add_argument("image", type=Path, help="input image")
    parser.add_argument("image1", nargs="?", type=Path, help="input image1")
    parser.add_argument("--window", type=str, default="box")
    parser.add_argument("--k", type=convolution.positive_float, default=0.04)
    parser.add_argument("--radius", type=int, default=5)
    parser.add_argument("--ratio-thresh", type=float, default=8)
    parser.add_argument("--rel-threshold", type=float, default=0.001)
    parser.add_argument("--out-dir", type=Path, default=Path("Data"))
    args = parser.parse_args()

    img_path: Path = args.image
    with Image.open(img_path) as img:
        rgb: NDArray[np.uint8] = np.asarray(img.convert("RGB"))
        img_gray = Ex1Blur.to_gray_img(rgb).astype(np.float32)

    if args.image1 is not None:
        img_path1: Path = args.image1
        with Image.open(img_path1) as img1:
            rgb1: NDArray[np.uint8] = np.asarray(img1.convert("RGB"))
            img_gray1 = Ex1Blur.to_gray_img(rgb1).astype(np.float32)        

    test_data: Path = args.out_dir

    test_data.mkdir(parents=True, exist_ok=True)

    detect_fn = partial(detect_and_describe, radius=args.radius, rel_threshold= args.rel_threshold, pairs=None, k = args.k, window=args.window)
    orig_features:Features  = detect_fn(img_gray, 800)

    if args.image1 is None:
        h, w = img_gray.shape[:2]
        m_trans = np.array(
            [[1.0, 0.0, 5.0], [0.0, 1.0, 4.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        m_scale_shift = np.array(
            [[0.9, 0.0, 0.0], [0.0, 0.9, 5.0], [0.0, 0.0, 1.0]], dtype=np.float32)
        src_pts = np.float32([[0, 0], [w - 1, 0.0], [w - 1, h - 1], [0.0, h - 1]])
        dst_pts = np.float32(
            [
                [w * 0.01, h * 0.02],
                [0.95 * (w), 0.03 * h],
                [0.94 * w, 0.94 * h],
                [0.05 * w, 0.96 * h],
            ]
        )
        m_persp = cv2.getPerspectiveTransform(src_pts, dst_pts)
        pairs = [("trans", m_trans), ("scale_shift", m_scale_shift), ("persp", m_persp)]

        for pair in pairs:
            warped = cv2.warpPerspective(img_gray, pair[1], (w, h))
            trans_features:Features = detect_fn(warped, 800)
            result: MatchResult = match_descriptors(orig_features.descriptors, trans_features.descriptors)
            stats:tuple[int, float, float] = evaluate_matches(result, orig_features.points, trans_features.points, pair[1])
            logger.info("%s: matches=%d precision=%.3f median_err=%.2f px", pair[0], stats[0], stats[1], stats[2])
    else:
        other_image_features: Features = detect_fn(img_gray1, 800)
        result: MatchResult = match_descriptors(orig_features.descriptors, other_image_features.descriptors, ratio_thresh=args.ratio_thresh)
        #stats:tuple[int, float, float] = evaluate_matches(result, orig_features.points, other_image_features.points)
        logger.info("matches=%d (of %d / %d keypoints)", len(result.query_idx), len(orig_features.points), len(other_image_features.points))

if __name__ == "__main__":
    main()
