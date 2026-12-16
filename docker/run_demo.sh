#!/usr/bin/env bash
# AB3DMOT headless demo: track the bundled PointRCNN detections on the KITTI MOT val
# split, evaluate (3D IoU 0.25/0.5/0.7, 2D IoU 0.5) against the bundled labels and
# compare every metric with docs/KITTI.md.
# Output folder: $AB3DMOT_OUT (default: a new temporary directory).
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${AB3DMOT_OUT:-$(mktemp -d -t ab3dmot.XXXXXX)}"
mkdir -p "$OUT"
# the upstream scripts use paths relative to the working directory
# (./configs, ./data, ./scripts/KITTI, ./results/KITTI)
for d in configs data scripts; do ln -sfn "$REPO/$d" "$OUT/$d"; done
mkdir -p "$OUT/results"
# scripts/post_processing/combine_trk_cat.py resolves <repo>/results from its own path
if [ ! -e "$REPO/results" ] || [ -L "$REPO/results" ]; then ln -sfn "$OUT/results" "$REPO/results"; fi
cd "$OUT" || exit 1
export PYTHONPATH="$REPO:${PYTHONPATH:-}"
# one BLAS thread per process: the tracker works on tiny matrices
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1

echo "[demo] output: $OUT/results/KITTI"
echo "[demo] step 1/3: tracking (main.py --dataset KITTI --split val --det_name pointrcnn)"
python3 "$REPO/main.py" --dataset KITTI --split val --det_name pointrcnn > tracking.log 2>&1
rc=$?
tr '\r' '\n' < tracking.log | grep -E "FPS|Done|Error|error" | grep -v processing
if [ $rc -ne 0 ]; then echo "[demo] RESULT: FAIL (tracking exit $rc)"; exit 1; fi

echo "[demo] step 2/3: KITTI evaluation (scripts/KITTI/evaluate.py)"
fail=0
while read -r sha dim thres; do
    python3 "$REPO/scripts/KITTI/evaluate.py" "$sha" 1 "$dim" "$thres" > "eval_${sha}_${dim}_${thres}.log" 2>&1 \
        || { echo "[demo] evaluate.py $sha $dim $thres failed"; fail=1; }
    # evaluate.py writes summary_<class>_average_eval<dim>.txt without the IoU threshold
    # in the name; keep a copy per setting before the next run overwrites it
    mkdir -p "results/KITTI/${sha}_${dim}_${thres}"
    cp results/KITTI/"$sha"/summary_*_average_eval"$dim".txt "results/KITTI/${sha}_${dim}_${thres}/" 2>/dev/null
done <<'LIST'
pointrcnn_val_H1 3D 0.25
pointrcnn_val_H1 3D 0.5
pointrcnn_Car_val_H1 3D 0.7
pointrcnn_val_H1 2D 0.5
LIST

echo "[demo] step 3/3: compare with docs/KITTI.md"
python3 "$REPO/docker/check_metrics.py" results/KITTI || fail=1
if [ $fail -eq 0 ]; then echo "[demo] RESULT: PASS"; else echo "[demo] RESULT: FAIL"; exit 1; fi
