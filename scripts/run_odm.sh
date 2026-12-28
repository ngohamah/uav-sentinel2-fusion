#!/bin/sh
# Images are already reflectance, so ODM's own radiometric calibration stays off.
set -eu
docker run --rm --name "odm-$1" -v "$PWD/data":/datasets opendronemap/odm:3.6.2 \
  --project-path /datasets "$1" --radiometric-calibration none --dsm \
  --orthophoto-resolution 2 --dem-resolution 5 --feature-quality high --pc-quality low \
  --matcher-neighbors 16 --max-concurrency 4 --optimize-disk-space > "data/$1/odm.log" 2>&1
