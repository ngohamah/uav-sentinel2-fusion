from pathlib import Path

import numpy as np
import pytest

from uavfusion import radiometry as r


def make_frame(**kw):
    base = dict(
        path=Path("IMG_0000_4.tif"), band=4, wavelength=842, exposure=0.001, gain=1.0,
        dark=4000.0, radiometric=(2e-4, 0.0, 0.0),
        vignette_powers=np.array([[0, 0]]), vignette_coeffs=np.array([1.0]),
        irradiance=0.33, panel_albedo=0.5,
        panel_polygon=np.array([[2, 2], [7, 2], [7, 7], [2, 7]]),
        width=10, height=10, pixel_offset=8,
    )
    return r.Frame(**{**base, **kw})


def test_dark_level_maps_to_zero_and_never_negative():
    assert r.radiance(make_frame(), np.full((10, 10), 4000)).max() == 0
    assert r.radiance(make_frame(), np.full((10, 10), 100)).min() == 0


def test_radiance_is_invariant_to_exposure_and_gain():
    a = r.radiance(make_frame(), np.full((10, 10), 14000))
    b = r.radiance(make_frame(exposure=0.002, gain=2.0), np.full((10, 10), 44000))
    np.testing.assert_allclose(a, b)


def test_vignette_correction_flattens_a_uniform_target():
    frame = make_frame(
        vignette_powers=np.array([[0, 0], [1, 0], [2, 0]]),
        vignette_coeffs=np.array([0.5, 2.0, -2.0]),
    )
    dn = 4000 + 20000 * np.broadcast_to(r.vignette(frame), (10, 10))
    out = r.radiance(frame, dn)
    np.testing.assert_allclose(out, out[0, 0])


def test_calibrated_file_keeps_metadata_and_hits_panel_albedo(tmp_path, monkeypatch):
    src = tmp_path / "IMG_0000_4.tif"
    dn = np.full((10, 10), 30000, "<u2")
    src.write_bytes(b"HEADER__" + dn.tobytes() + b"METADATA")
    frame = make_frame(path=src)
    monkeypatch.setattr(r, "read_frame", lambda _: frame)
    gain = frame.panel_albedo / r.panel_reflectance(frame)
    out = tmp_path / "out"
    out.mkdir()
    r.calibrate_file(src, out, {4: {"gain": gain}})
    data = (out / src.name).read_bytes()
    assert data[:8] == b"HEADER__" and data[-8:] == b"METADATA"
    values = np.frombuffer(data[8:-8], "<u2") / r.SCALE
    assert values == pytest.approx(0.5, abs=1e-4)
