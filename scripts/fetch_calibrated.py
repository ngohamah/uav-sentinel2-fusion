"""Download raw captures and keep only the calibrated versions. Safe to re-run."""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from uavfusion.radiometry import calibrate_file, panel_gains

URL = "https://raw.githubusercontent.com/idt-fhac/odm_data_buergewald/main/images/"
project = Path(sys.argv[1])
out = project / "images"
panel = Path("data/panel")
panel.mkdir(parents=True, exist_ok=True)
for name in [f"IMG_{i:04d}_{b}.tif" for i in range(4) for b in range(1, 6)]:  # panel photos
    if not (panel / name).exists():
        subprocess.run(["curl", "-sf", "--retry", "5", "-m", "180", "-o", panel / name, URL + name],
                       check=True)
gains = panel_gains(panel)


def fetch(name: str) -> float:
    with tempfile.TemporaryDirectory() as tmp:
        raw = Path(tmp) / name
        subprocess.run(["curl", "-sf", "--retry", "5", "--retry-all-errors", "-m", "180",
                        "-o", raw, URL + name], check=True)
        clipped = calibrate_file(raw, Path(tmp), gains)
        shutil.move(raw, out / name)  # only complete files reach the project
        return clipped


captures = (project / "captures.txt").read_text().split()
todo = [n for c in captures for b in range(1, 6) if not (out / (n := f"{c}_{b}.tif")).exists()]
with ThreadPoolExecutor(8) as pool:
    clipped = list(pool.map(fetch, todo))
print(f"fetched {len(todo)}, have {len(list(out.glob('*.tif')))} of {5 * len(captures)}; "
      f"worst clipping {100 * max(clipped, default=0):.2f}%")
