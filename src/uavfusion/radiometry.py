"""Raw MicaSense RedEdge-P digital numbers -> surface reflectance.

Steps: dark level, 2-D vignetting, row gradient, exposure and gain -> radiance;
divide by downwelling irradiance from the light sensor (DLS) -> reflectance;
then a per-band gain that makes the calibration panel match its known albedo.

This runs before OpenDroneMap because ODM 3.6.2 reads neither the 2-D vignetting
polynomial nor the DLS horizontal irradiance tag in these files, and it does not
support calibration panels.
"""

from __future__ import annotations

import argparse
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import exifread
import numpy as np
from matplotlib.path import Path as Polygon

# DN stored in the calibrated files = reflectance * SCALE. Leaves can exceed
# 1.0 in NIR under direct sun, so there is headroom up to ~1.6.
SCALE = 40000
DLS_TO_SI = 0.01  # uW/cm2/nm -> W/m2/nm


@dataclass
class Frame:
    path: Path
    band: int
    wavelength: float
    exposure: float
    gain: float
    dark: float
    radiometric: tuple[float, float, float]
    vignette_powers: np.ndarray
    vignette_coeffs: np.ndarray
    irradiance: float
    panel_albedo: float | None
    panel_polygon: np.ndarray | None
    width: int
    height: int
    pixel_offset: int


def _xmp_values(xmp: str, tag: str) -> list[float] | None:
    match = re.search(rf"<{tag}>(.*?)</{tag}>", xmp, re.S)
    if not match:
        return None
    items = re.findall(r"<rdf:li>(.*?)</rdf:li>", match[1], re.S) or [match[1]]
    return [float(v) for v in ",".join(items).split(",")]


def read_frame(path: Path) -> Frame:
    path = Path(path)
    data = path.read_bytes()
    start = data.find(b"<x:xmpmeta")
    xmp = data[start : data.find(b"</x:xmpmeta>", start)].decode("latin1")
    with path.open("rb") as handle:
        exif = exifread.process_file(handle, details=False)

    if exif["Image Compression"].values[0] != 1:
        raise ValueError(f"{path.name}: expected uncompressed TIFF")
    width = exif["Image ImageWidth"].values[0]
    height = exif["Image ImageLength"].values[0]
    offsets = exif["Image StripOffsets"].values
    counts = exif["Image StripByteCounts"].values
    if any(o + c != n for o, c, n in zip(offsets, counts, offsets[1:])):
        raise ValueError(f"{path.name}: pixel strips are not contiguous")

    iso = exif.get("EXIF ISOSpeed") or exif["EXIF ISOSpeedRatings"]
    powers = _xmp_values(xmp, "Camera:VignettingPolynomial2DName")
    polygon = _xmp_values(xmp, "Camera:ReflectArea")
    albedo = _xmp_values(xmp, "Camera:Albedo")
    return Frame(
        path=path,
        band=int(path.stem.rsplit("_", 1)[1]),
        wavelength=_xmp_values(xmp, "Camera:CentralWavelength")[0],
        exposure=float(exif["EXIF ExposureTime"].values[0]),
        gain=iso.values[0] / 100,
        dark=float(np.mean(_xmp_values(xmp, "MicaSense:DarkRowValue"))),
        radiometric=tuple(_xmp_values(xmp, "MicaSense:RadiometricCalibration")),
        vignette_powers=np.array(powers, dtype=int).reshape(-1, 2),
        vignette_coeffs=np.array(_xmp_values(xmp, "Camera:VignettingPolynomial2D")),
        irradiance=_xmp_values(xmp, "DLS:HorizontalIrradiance")[0] * DLS_TO_SI,
        panel_albedo=albedo[0] if albedo else None,
        panel_polygon=np.reshape(polygon, (-1, 2)) if polygon else None,
        width=width,
        height=height,
        pixel_offset=offsets[0],
    )


def read_dn(frame: Frame) -> np.ndarray:
    return np.fromfile(
        frame.path, dtype="<u2", count=frame.width * frame.height, offset=frame.pixel_offset
    ).reshape(frame.height, frame.width)


def vignette(frame: Frame) -> np.ndarray:
    """Relative light falloff across the image (1.0 = unattenuated)."""
    x = np.arange(frame.width) / frame.width
    y = np.arange(frame.height)[:, None] / frame.height
    return sum(
        c * x**i * y**j for c, (i, j) in zip(frame.vignette_coeffs, frame.vignette_powers)
    )


def radiance(frame: Frame, dn: np.ndarray | None = None) -> np.ndarray:
    dn = read_dn(frame) if dn is None else dn
    a1, a2, a3 = frame.radiometric
    y = np.arange(frame.height)[:, None]
    row = 1 / (1 + a2 * y / frame.exposure - a3 * y)
    signal = np.clip(dn.astype(np.float64) - frame.dark, 0, None) / 65536
    return a1 * signal / vignette(frame) * row / (frame.gain * frame.exposure)


def reflectance(frame: Frame, panel_gain: float = 1.0) -> np.ndarray:
    return panel_gain * np.pi * radiance(frame) / frame.irradiance


def panel_reflectance(frame: Frame) -> float:
    """Mean uncorrected reflectance inside the panel polygon."""
    yy, xx = np.mgrid[: frame.height, : frame.width]
    inside = Polygon(frame.panel_polygon).contains_points(np.c_[xx.ravel(), yy.ravel()])
    return float(reflectance(frame).ravel()[inside].mean())


def panel_gains(panel_dir: Path) -> dict[int, dict]:
    """Median gain per band over every panel image that has a detected polygon."""
    ratios: dict[int, list[float]] = {}
    for path in sorted(Path(panel_dir).glob("*.tif")):
        frame = read_frame(path)
        if frame.panel_polygon is not None:
            ratios.setdefault(frame.band, []).append(frame.panel_albedo / panel_reflectance(frame))
    return {
        b: {"gain": float(np.median(r)), "spread": float(np.ptp(r)), "n": len(r)}
        for b, r in sorted(ratios.items())
    }


def calibrate_file(path: Path, out_dir: Path, gains: dict[int, dict]) -> float:
    """Write a copy whose pixels are scaled reflectance; all metadata is preserved.

    Returns the fraction of pixels clipped at the top of the output range.
    """
    frame = read_frame(path)
    scaled = np.rint(reflectance(frame, gains[frame.band]["gain"]) * SCALE)
    clipped = float((scaled > 65535).mean())
    pixels = np.clip(scaled, 1, 65535).astype("<u2").tobytes()
    data = bytearray(frame.path.read_bytes())
    data[frame.pixel_offset : frame.pixel_offset + len(pixels)] = pixels
    (Path(out_dir) / frame.path.name).write_bytes(data)
    return clipped


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("panel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    gains = panel_gains(args.panel)
    for band, g in gains.items():
        print(f"band {band}: panel gain {g['gain']:.3f} (range {g['spread']:.3f}, n={g['n']})")
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.images.glob("IMG_*_[1-5].tif"))
    with ProcessPoolExecutor(args.workers) as pool:
        clipped = list(pool.map(partial(calibrate_file, out_dir=args.out, gains=gains), files))
    print(f"calibrated {len(files)} images; worst clipping {100 * max(clipped):.2f}% of pixels")


if __name__ == "__main__":
    main()
