#!/usr/bin/env bash
# Build the minimal KITTI tracking tree AB3DMOT needs for the val split, without the
# 15 GB image archive:
#   data/KITTI/tracking/training/oxts/<seq>.txt      <- KITTI data_tracking_oxts.zip (8 MB)
#   data/KITTI/tracking/training/calib/<seq>.txt     <- bundled data/KITTI/mini/training/calib
#   data/KITTI/tracking/training/image_02/<seq>/NNNNNN.png
#       empty placeholders: main.py only lists this folder to get the frame range
#       (images are read only when vis: true). One placeholder per oxts line
#       (KITTI has one GPS/IMU record per camera frame) for every val sequence in
#       the bundled scripts/KITTI/evaluate_tracking.seqmap.val.
# Usage: docker/prepare_kitti.sh <repo_root>
set -euo pipefail
ROOT="${1:-.}"
OXTS_URL="${KITTI_OXTS_URL:-https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_oxts.zip}"
OXTS_SHA256="0b93e47a01d9479b7aeffcad50c0a08566f723119b6dfb7a11da3466acaf02de"

TRK="$ROOT/data/KITTI/tracking"
# upstream tracks data/KITTI/tracking as a symlink to the authors' NAS; replace it
if [ -L "$TRK" ]; then rm "$TRK"; fi
mkdir -p "$TRK/training/oxts" "$TRK/training/calib" "$TRK/training/image_02"

TMP="$(mktemp -d)"
curl -fsSL --retry 3 -o "$TMP/oxts.zip" "$OXTS_URL"
echo "$OXTS_SHA256  $TMP/oxts.zip" | sha256sum -c -
unzip -q "$TMP/oxts.zip" 'training/oxts/*' -d "$TMP"
cp "$TMP"/training/oxts/*.txt "$TRK/training/oxts/"
rm -rf "$TMP"

cp "$ROOT"/data/KITTI/mini/training/calib/*.txt "$TRK/training/calib/"

while read -r seq _ _ _ || [ -n "$seq" ]; do
    d="$TRK/training/image_02/$seq"
    n="$(wc -l < "$TRK/training/oxts/$seq.txt")"
    mkdir -p "$d"
    for ((f=0; f<n; f++)); do : > "$(printf '%s/%06d.png' "$d" "$f")"; done
done < "$ROOT/scripts/KITTI/evaluate_tracking.seqmap.val"
echo "[prepare] KITTI val tree ready: $(ls "$TRK/training/oxts" | wc -l) oxts, $(ls "$TRK/training/image_02" | wc -l) seqs"
