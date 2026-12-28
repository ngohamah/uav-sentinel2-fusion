"""Draw the README figures from data/half. Usage: make_figures.py"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

import analyse as a
from uavfusion import fusion as f

INK, MUTED, GRID, BLUE, ORANGE = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230"
SEQ = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"])
SEQ.set_bad("#ffffff")
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": MUTED,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": "#c2c2c2",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 11, "axes.titlelocation": "left"})

result = json.load(open("results/half.json"))
_, d = a.run("data/half/odm_orthophoto/odm_orthophoto.tif")
t, uav, cover, bands = d["t"], d["uav"], d["cover"], d["aligned"]
h, w = cover.shape
extent = np.array([0, w * a.GRID, 0, h * a.GRID])


def to_local(x, y):
    return x - t.c, y - (t.f - h * a.GRID)


def pixel_map(ax, values, x, y):
    lx, ly = to_local(x, y)
    cols, rows = np.round((lx - lx.min()) / 10).astype(int), np.round((ly - ly.min()) / 10).astype(int)
    img = np.full((rows.max() + 1, cols.max() + 1), np.nan)
    img[rows, cols] = values
    return ax.imshow(img, origin="lower", cmap=SEQ, vmin=0.2, vmax=1, interpolation="nearest",
                     extent=[lx.min() - 5, lx.max() + 5, ly.min() - 5, ly.max() + 5])


# 1. Maps
fig, axes = plt.subplots(1, 4, figsize=(12, 5.2), layout="constrained")
rgb = np.dstack([uav[k] for k in ("Red", "Green", "Blue")]) / 0.2
rgb[cover < 0.5] = 1
axes[0].imshow(np.clip(np.nan_to_num(rgb, nan=1), 0, 1) ** 0.8, extent=extent)
fine = f.ndvi(uav["NIR"], uav["Red"])
fine[cover < 0.5] = np.nan
axes[1].imshow(fine, extent=extent, cmap=SEQ, vmin=0.2, vmax=1)
n, r = bands["nir"], bands["red"]
pixel_map(axes[2], f.ndvi(n["cv"], r["cv"]), n["x"], n["y"])
im = pixel_map(axes[3], f.ndvi(n["ref"], r["ref"]), n["x"], n["y"])
for ax, title in zip(axes, ("Drone, true colour", "Drone NDVI, 0.5 m", "Drone NDVI at 10 m,\nharmonised",
                            "Sentinel-2 NDVI, 10 m")):
    ax.set(title=title, xlim=extent[:2], ylim=extent[2:], xticks=[0, 50, 100], yticks=[0, 50, 100, 150])
    ax.set_aspect("equal")
axes[0].set(xlabel="metres east", ylabel="metres north")
fig.colorbar(im, ax=axes, shrink=0.6, label="NDVI").outline.set_visible(False)
fig.savefig("results/maps.png", dpi=130)

# 2. Band agreement
fig, axes = plt.subplots(1, 4, figsize=(13, 3.9), layout="constrained")
for ax, b in zip(axes, a.TEN_M):
    v, m = bands[b], result["bands"][b]
    every = np.concatenate([v["uav"], v["cv"], v["ref"]])
    lim = np.array([every.min(), every.max()])
    lim += np.array([-0.08, 0.08]) * np.ptp(lim)
    ax.plot(lim, lim, color="#c2c2c2", lw=1, zorder=1)
    for values, colour, label in ((v["uav"], BLUE, "Panel-calibrated only"),
                                  (v["cv"], ORANGE, "Band-adjusted, held-out blocks")):
        ax.scatter(values, v["ref"], s=34, color=colour, edgecolor="white", lw=0.8, label=label, zorder=2)
    ax.set(xlim=lim, ylim=lim, xlabel="Drone reflectance at 10 m",
           title=f"{b.capitalize() if b != 'nir' else 'NIR'}\nRMSE {m['raw']['rmse']:.3f} → {m['harmonised_cv']['rmse']:.3f}")
    ax.set_aspect("equal")
    ax.locator_params(nbins=5)
    ax.grid(color=GRID, lw=0.6)
    ax.set_axisbelow(True)
axes[0].set_ylabel("Sentinel-2 reflectance")
fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, frameon=False)
fig.savefig("results/bands.png", dpi=130)

# 3. Alignment
fig, ax = plt.subplots(figsize=(5.8, 4.8), layout="constrained")
o = a.OFFSETS
im = ax.imshow(d["scores"], origin="lower", cmap=SEQ, extent=[o[0] - .25, o[-1] + .25] * 2)
e, nn = result["shift_95pct_east_m"], result["shift_95pct_north_m"]
ax.errorbar(*d["shift"], xerr=[[d["shift"][0] - e[0]], [e[1] - d["shift"][0]]],
            yerr=[[d["shift"][1] - nn[0]], [nn[1] - d["shift"][1]]], fmt="o", ms=8, color=ORANGE,
            mec="white", lw=2)
ax.set(xlabel="Shift east (m)", ylabel="Shift north (m)",
       title="Match with Sentinel-2 by shift\nPoint: best; bars: 95% block-bootstrap range")
fig.colorbar(im, label="Mean correlation, 4 bands").outline.set_visible(False)
fig.savefig("results/alignment.png", dpi=130)
