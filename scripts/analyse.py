"""Compare a UAV reflectance orthomosaic with Sentinel-2. Usage: analyse.py data/half"""
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio.windows import Window

from uavfusion import fusion as f
from uavfusion.radiometry import SCALE

GRID = 0.5  # m, working resolution
PAIRS = {"blue": "Blue", "green": "Green", "red": "Red", "nir": "NIR",
         "rededge1": "Rededge", "nir08": "NIR"}
TEN_M = ["blue", "green", "red", "nir"]
MIN_PIXELS = 20  # fewer than this and a band is reported as "not enough data"
OFFSETS = np.arange(-15, 15.01, 0.5)


def load_uav(path):
    with rasterio.open(path) as src:
        factor = round(GRID / src.res[0])
        names = list(src.descriptions)
        alpha = src.count
        rows = src.height // factor
        bands = {n: [] for n in names[:-1]}
        cover = []
        step = 40 * factor
        for top in range(0, rows * factor, step):  # strips keep memory low
            win = Window(0, top, src.width, min(step, rows * factor - top))
            valid = src.read(alpha, window=win) > 0
            for i, n in enumerate(names[:-1], 1):
                mean, frac = f.block_average(src.read(i, window=win) / SCALE, valid, factor)
                bands[n].append(mean)
            cover.append(frac)
        transform = src.transform @ rasterio.Affine.scale(factor)
        return {n: np.vstack(v) for n, v in bands.items()}, np.vstack(cover), transform


def load_s2(band):
    with rasterio.open(f"data/s2/{band}.tif") as src:
        xs, ys = f.pixel_centres(src.transform, src.shape)
        return src.read(1).ravel() / 1e4, xs.ravel(), ys.ravel(), src.res[0]


def degraded(uav, cover, name, res, sigma):
    return f.blur(uav[name], cover, sigma * res / GRID)


def strip_blocks(x, y, size=30):
    """Label pixels by 30 m sections along the flight strip (120 deg from east)."""
    along = x * np.cos(np.radians(120)) + y * np.sin(np.radians(120))
    return np.floor((along - along.min()) / size).astype(int)


def run(path, sigma=f.PSF_SIGMA, fixed_shift=None):
    uav, cover, t = load_uav(path)
    fields = {b: degraded(uav, cover, PAIRS[b], 10, sigma)[0] for b in TEN_M}
    weight = f.blur(cover, cover, sigma * 10 / GRID)[1]
    s2 = {b: load_s2(b) for b in PAIRS}
    _, xs, ys, _ = s2["nir"]

    # Candidate pixels: well inside the mosaic, so they stay covered while shifting.
    use = np.nan_to_num(f.sample(weight, t, xs, ys)) > 0.95
    if use.sum() < MIN_PIXELS:
        raise SystemExit(f"Mosaic too small: only {use.sum()} usable Sentinel-2 pixels")
    scores = {b: f.shift_scores(fields[b], t, s2[b][0][use], xs[use], ys[use], OFFSETS)
              for b in TEN_M}
    mean_score = np.nanmean([scores[b] for b in TEN_M], axis=0)
    shift = fixed_shift or f.best_shift(mean_score, OFFSETS)
    zero = len(OFFSETS) // 2
    result = {
        "psf_sigma": sigma, "shift_east_m": shift[0], "shift_north_m": shift[1],
        "mean_r_before": float(mean_score[zero, zero]), "mean_r_best": float(np.nanmax(mean_score)),
        "shift_by_band": {b: f.best_shift(scores[b], OFFSETS) for b in TEN_M},
        "bands": {},
    }

    if fixed_shift is None and sigma == f.PSF_SIGMA:
        boot = f.bootstrap_shift([fields[b] for b in TEN_M], t, [s2[b][0][use] for b in TEN_M],
                                 xs[use], ys[use], strip_blocks(xs[use], ys[use]), OFFSETS)
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        result["shift_95pct_east_m"], result["shift_95pct_north_m"] = [lo[0], hi[0]], [lo[1], hi[1]]

    aligned = {}
    for b, name in PAIRS.items():
        ref, x, y, res = s2[b]
        field, w = degraded(uav, cover, name, res, sigma)
        ok = np.nan_to_num(f.sample(w, t, x, y, shift)) > 0.98
        entry = result["bands"][b] = {"n": int(ok.sum()), "res_m": res}
        if entry["n"] < MIN_PIXELS:
            entry["note"] = "not enough pixels"
            continue
        pred, blocks = f.sample(field, t, x[ok], y[ok], shift), strip_blocks(x[ok], y[ok])
        fitted = f.blocked_cv(pred, ref[ok], blocks)
        entry["blocks"] = len(np.unique(blocks))
        entry["raw"] = f.metrics(pred, ref[ok])
        entry["gain"], entry["offset"] = f.fit_line(pred, ref[ok])
        entry["harmonised_cv"] = f.metrics(fitted, ref[ok])
        aligned[b] = dict(uav=pred, ref=ref[ok], cv=fitted, x=x[ok], y=y[ok])

    if not {"nir", "red"} <= aligned.keys():
        raise SystemExit("Mosaic too small: not enough fully covered Sentinel-2 pixels")
    n, r = aligned["nir"], aligned["red"]
    ref = f.ndvi(n["ref"], r["ref"])
    result["ndvi"] = {"raw": f.metrics(f.ndvi(n["uav"], r["uav"]), ref),
                      "harmonised_cv": f.metrics(f.ndvi(n["cv"], r["cv"]), ref)}
    return result, dict(uav=uav, cover=cover, t=t, aligned=aligned, scores=mean_score, shift=shift)


if __name__ == "__main__":
    ortho = Path(sys.argv[1]) / "odm_orthophoto/odm_orthophoto.tif"
    result, _ = run(ortho)
    result["sensitivity"] = []
    for sigma, fixed in ((0.4, None), (0.7, None), (f.PSF_SIGMA, (0.0, 0.0))):
        alt = run(ortho, sigma, fixed)[0]
        result["sensitivity"].append({
            "psf_sigma": sigma, "shift": [alt["shift_east_m"], alt["shift_north_m"]],
            "n": alt["bands"]["nir"]["n"],
            "rmse_cv": {b: alt["bands"][b]["harmonised_cv"]["rmse"] for b in TEN_M},
            "ndvi_rmse_raw": alt["ndvi"]["raw"]["rmse"],
            "ndvi_rmse_cv": alt["ndvi"]["harmonised_cv"]["rmse"]})
    text = json.dumps(result, indent=2)
    Path("results").mkdir(exist_ok=True)
    Path(f"results/{Path(sys.argv[1]).name}.json").write_text(text)
    print(text)
