# UAV and Sentinel-2 fusion

Takes raw multispectral drone images of a field, turns them into calibrated surface
reflectance, builds an orthomosaic, and compares it with a Sentinel-2 image taken **during
the same flight**.

![Maps](results/maps.png)

## Result

Compared on 46 Sentinel-2 pixels (10 m) over a 160 m strip of field. "Adjusted" means a gain
and offset per band, scored on 30 m sections of field that were left out of the fit.

| | RMSE, panel calibration only | RMSE, adjusted | Bias before adjustment |
|---|---|---|---|
| Blue | 0.023 | 0.003 | -0.023 |
| Green | 0.013 | 0.005 | -0.011 |
| Red | 0.014 | 0.006 | -0.010 |
| NIR | 0.017 | 0.018 | +0.009 |
| NDVI | 0.056 | 0.013 | +0.046 |

- **Adjustment helps the visible bands and NDVI, but not NIR**, where the error is scatter
  rather than bias.
- **Alignment is good to a few metres, not better.** The best shift is 1.0 m east, 1.5 m
  south, but the 95% range is -1.0 to +5.5 m east and -2.0 to +1.0 m north. That includes no
  shift at all, and applying the shift barely changes the match (r 0.950 to 0.952).
- **The conclusions do not depend on that shift or on the assumed sensor blur.** Adjusted NDVI
  RMSE is 0.013 to 0.022 across the alternatives tried (`sensitivity` in `results/half.json`).

![Bands](results/bands.png)
![Alignment](results/alignment.png)

## How it works

1. **Radiometry** (`radiometry.py`): dark level, 2-D vignetting, row gradient, exposure and gain
   give radiance. Dividing by the drone's light-sensor irradiance gives reflectance. A gain per
   band then makes the calibration panel match its known albedo (gains 0.84 to 1.09).
2. **Orthomosaic** (`run_odm.sh`): OpenDroneMap 3.6.2 with its own radiometric step off. For these
   files that version reads neither the 2-D vignetting nor the light-sensor irradiance tag, and it
   does not support panels. All 348 captures were reconstructed, with a 0.47 px mean
   reprojection error.
3. **Matching scales** (`fusion.py`): blur the mosaic with an approximate Sentinel-2 point spread
   function and sample it at the satellite's pixel centres. Partly covered pixels are dropped.
4. **Alignment**: try shifts in 0.5 m steps, keep the best mean correlation over four bands, and
   resample whole 30 m sections to see how firmly the shift is determined.
5. **Band adjustment**: fit a line per band and score it on held-out sections. Neighbouring pixels
   share light, so a random split would flatter the result.

## Limits

- One field, one date and 46 pixels in 5 sections. The gains are not general conversion factors
  between these sensors.
- No ground control points or RTK, so absolute position relies on ordinary drone GPS.
- The shift was chosen using all pixels, including those later held out. Using no shift gives
  almost the same errors.
- No correction for viewing angle (BRDF). The blur is a Gaussian approximation, not the measured
  sensor response.
- The band adjustment absorbs everything that differs: band shapes, atmospheric correction,
  calibration error and viewing angle. It does not say which one is responsible.
- The 20 m bands (red edge, B8A) are not evaluated: only one pixel was fully covered.
- Only half the survey was processed, to save disk space.

## Run it

Needs Python 3.11+, `curl`, Docker and about 10 GB of free disk. On an 8-core laptop, the download
took 17 minutes and the mosaic 44 minutes.

```sh
python3 -m venv .venv && . .venv/bin/activate && pip install -e '.[dev]'
pytest
python scripts/select_captures.py
python scripts/fetch_calibrated.py data/half
./scripts/run_odm.sh half
python scripts/fetch_sentinel2.py
python scripts/analyse.py data/half
python scripts/make_figures.py
```

## Data

- Drone: [Bürgewald Multispectral Sample Dataset](https://github.com/idt-fhac/odm_data_buergewald),
  MicaSense RedEdge-P, 7 March 2024, 10:29 to 10:58 UTC, CC0 1.0.
- Satellite: Sentinel-2A L2A, tile 32ULB, 7 March 2024, 10:46 UTC, from Earth Search.
  Contains modified Copernicus Sentinel data 2024.
