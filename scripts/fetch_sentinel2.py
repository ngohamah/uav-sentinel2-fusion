"""Cut a small chip around the field from the Sentinel-2A L2A scene of 2024-03-07."""
import json
import subprocess
from pathlib import Path

import rasterio
from rasterio.windows import from_bounds

ITEM = ("https://earth-search.aws.element84.com/v1/collections/sentinel-2-l2a/items/"
        "S2A_32ULB_20240307_0_L2A")
BOUNDS = (325900, 5637200, 326700, 5638000)

item = json.loads(subprocess.check_output(["curl", "-sf", "-m", "60", ITEM]))
# These COGs already include the -0.1 offset of processing baseline 04.00+, even
# though the band metadata still lists it. Applying it again gives negative values.
assert item["properties"]["earthsearch:boa_offset_applied"] is True
out = Path("data/s2")
out.mkdir(parents=True, exist_ok=True)
for band in ["blue", "green", "red", "nir", "rededge1", "nir08", "scl"]:
    with rasterio.open(item["assets"][band]["href"]) as src:
        window = from_bounds(*BOUNDS, src.transform).round_offsets().round_lengths()
        profile = dict(driver="GTiff", dtype=src.dtypes[0], count=1, crs=src.crs, nodata=0,
                       width=window.width, height=window.height,
                       transform=src.window_transform(window))
        with rasterio.open(out / f"{band}.tif", "w", **profile) as dst:
            dst.write(src.read(1, window=window), 1)
print(item["properties"]["datetime"], sorted(p.name for p in out.glob("*.tif")))
