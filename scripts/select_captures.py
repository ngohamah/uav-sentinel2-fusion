"""Pick a contiguous half of the survey (the field is a strip running along 120 deg)."""
import csv
import math
from pathlib import Path

rows = [(a, float(c), float(d)) for a, _, c, d, _ in csv.reader(open("inputs/positions.csv"))]
rows = [r for r in rows if int(r[0][4:]) >= 74]  # drop panel, take-off and transit frames
angle = math.radians(120)
along = lambda r: r[1] * math.cos(angle) + r[2] * math.sin(angle)
rows.sort(key=along)
half = rows[len(rows) // 2 :]
print(f"{len(rows)} survey captures over {along(rows[-1]) - along(rows[0]):.0f} m; "
      f"selected {len(half)} over {along(half[-1]) - along(half[0]):.0f} m")
Path("data/half").mkdir(parents=True, exist_ok=True)
Path("data/half/captures.txt").write_text("\n".join(sorted(r[0] for r in half)) + "\n")
