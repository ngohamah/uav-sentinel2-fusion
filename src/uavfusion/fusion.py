"""Bring a UAV reflectance orthomosaic onto the Sentinel-2 grid.

1. Simulate what Sentinel-2 would see: blur with the sensor point spread
   function, sample on the 10 m (or 20 m) grid.
2. Estimate the sub-pixel shift between the two by trying many offsets.
3. Fit per-band adjustment (gain + offset) and score it on held-out blocks.
"""

from __future__ import annotations

import numpy as np
from affine import Affine
from scipy.ndimage import gaussian_filter, map_coordinates

# Gaussian PSF width as a fraction of the pixel size. 0.55 gives a modulation
# transfer of ~0.22 at the Nyquist frequency: an approximation, not the measured
# Sentinel-2 PSF. scripts/analyse.py reports how the results change with it.
PSF_SIGMA = 0.55


def block_average(array: np.ndarray, valid: np.ndarray, factor: int):
    """Mean of valid pixels and valid fraction in factor x factor blocks."""
    h, w = (s // factor * factor for s in valid.shape)
    v = valid[:h, :w].reshape(h // factor, factor, w // factor, factor)
    a = np.where(valid, array, 0)[..., :h, :w]
    a = a.reshape(*a.shape[:-2], h // factor, factor, w // factor, factor)
    count = v.sum((1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return a.sum((-3, -1)) / count, count / factor**2


def blur(array: np.ndarray, coverage: np.ndarray, sigma: float):
    """PSF blur normalised by coverage, so gaps and edges do not darken the result."""
    weight = gaussian_filter(coverage, sigma, mode="constant")
    total = gaussian_filter(np.where(coverage > 0, array, 0) * coverage, sigma, mode="constant")
    with np.errstate(invalid="ignore", divide="ignore"):
        return total / weight, weight


def sample(field: np.ndarray, transform: Affine, xs, ys, shift=(0.0, 0.0)) -> np.ndarray:
    """Bilinear value of `field` at map positions moved by -shift (east, north)."""
    cols, rows = ~transform @ (np.asarray(xs) - shift[0], np.asarray(ys) - shift[1])
    return map_coordinates(field, [rows - 0.5, cols - 0.5], order=1, cval=np.nan)


def pixel_centres(transform: Affine, shape: tuple[int, int]):
    rows, cols = np.mgrid[: shape[0], : shape[1]]
    return transform @ (cols + 0.5, rows + 0.5)


def shift_scores(field, transform, target, xs, ys, offsets) -> np.ndarray:
    """Pearson r between target and the UAV field for each (north, east) offset."""
    scores = np.full((len(offsets), len(offsets)), np.nan)
    for i, dn in enumerate(offsets):
        for j, de in enumerate(offsets):
            v = sample(field, transform, xs, ys, (de, dn))
            ok = np.isfinite(v)
            if ok.mean() > 0.9:
                scores[i, j] = np.corrcoef(v[ok], target[ok])[0, 1]
    return scores


def best_shift(scores: np.ndarray, offsets: np.ndarray) -> tuple[float, float]:
    """(east, north) shift of the UAV map that best matches the target."""
    i, j = np.unravel_index(np.nanargmax(scores), scores.shape)
    return float(offsets[j]), float(offsets[i])


def bootstrap_shift(field, transform, targets, xs, ys, blocks, offsets, n=500, seed=0):
    """Resample whole spatial blocks to see how firmly the shift is determined.

    `field` and `targets` are lists (one entry per band). Returns n (east, north) rows.
    """
    grid = [(de, dn) for dn in offsets for de in offsets]
    values = [np.array([sample(a, transform, xs, ys, g) for g in grid]) for a in field]
    rng, ids, out = np.random.default_rng(seed), np.unique(blocks), []
    members = [np.flatnonzero(blocks == b) for b in ids]
    for _ in range(n):
        pick = np.concatenate([members[k] for k in rng.integers(len(ids), size=len(ids))])
        score = 0
        for v, target in zip(values, targets):
            a = v[:, pick] - v[:, pick].mean(1, keepdims=True)
            b = target[pick] - target[pick].mean()
            score = score + (a @ b) / np.sqrt((a**2).sum(1) * (b**2).sum())
        out.append(grid[int(np.nanargmax(score))])
    return np.array(out)


def fit_line(x: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    gain, offset = np.polyfit(x, y, 1)
    return float(gain), float(offset)


def metrics(pred: np.ndarray, ref: np.ndarray) -> dict[str, float]:
    diff = pred - ref
    return {
        "bias": float(diff.mean()),
        "rmse": float(np.sqrt((diff**2).mean())),
        "r": float(np.corrcoef(pred, ref)[0, 1]),
    }


def blocked_cv(x: np.ndarray, y: np.ndarray, blocks: np.ndarray) -> np.ndarray:
    """Predict each spatial block from a line fitted on the others.

    Neighbouring pixels share light through the PSF, so random splits would
    make the error look better than it is.
    """
    pred = np.empty_like(y, dtype=float)
    for b in np.unique(blocks):
        test = blocks == b
        gain, offset = fit_line(x[~test], y[~test])
        pred[test] = gain * x[test] + offset
    return pred


def ndvi(nir: np.ndarray, red: np.ndarray) -> np.ndarray:
    return (nir - red) / (nir + red)
