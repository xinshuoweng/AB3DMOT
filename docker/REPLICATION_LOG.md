---
venue: IROS
year: 2020
repo: xinshuoweng__AB3DMOT
url: https://github.com/xinshuoweng/AB3DMOT
commit: 61f3bd7
paper: "3D Multi-Object Tracking: A Baseline and New Evaluation Metrics"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/prepare_kitti.sh, docker/run_demo.sh, docker/check_metrics.py
base_image: python:3.6-slim-buster
gpu_required: "no"
data: bundled PointRCNN detections, calib and val labels + downloaded KITTI tracking oxts (data_tracking_oxts.zip, 8 MB)
demo: AB3DMOT tracking of the bundled PointRCNN detections on the KITTI MOT val split (Car/Ped/Cyclist, 11 seqs), KITTI 3D/2D MOT evaluation, comparison with docs/KITTI.md
run_command: docker build -t osrr/xinshuoweng__ab3dmot:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/xinshuoweng__ab3dmot:demo
result: partial
result_detail: "KITTI val, 3 classes x 3908 frames tracked at 122/132/1093 FPS; all 10 rows of the docs/KITTI.md table (3D IoU 0.25/0.5/0.7, 2D IoU 0.5; sAMOTA, MOTA, MOTP, IDS, FRAG, FP, FN) reproduced exactly; RESULT: PASS"
fixes: buster apt sources moved to archive.debian.org; dangling data/KITTI/tracking symlink replaced at build time by oxts (KITTI S3) + bundled mini calib + empty image placeholders for the frame range; Xinshuo_PyToolbox fetched at pinned commit plus its deps (scikit-image, scikit-video, terminaltables); OMP/BLAS threads set to 1 (5x speed-up); per-threshold copies of evaluate.py summaries (same file name for every IoU); <repo>/results symlinked to the output dir for combine_trk_cat.py
image_size: 1.42 GB
build_minutes: 2
work_minutes: 55
date: "2026-12-16"
---

## Summary

AB3DMOT (3D Kalman filter + Hungarian association, ego-motion compensation) runs in a CPU-only Python 3.6
container. The default `docker run` tracks the bundled PointRCNN detections on the whole KITTI MOT validation
split, runs the repo's KITTI 3D/2D MOT evaluation (with the paper's sAMOTA/AMOTA/AMOTP metrics) for the four
settings documented in `docs/KITTI.md`, and compares every number with that table: all 10 class/setting rows
match exactly. Only the 8 MB KITTI GPS/IMU archive is downloaded (public S3 link, no form); the 15 GB image
archive is not needed.

## Repository

- Python only (numpy, numba, filterpy, scipy), no deep learning: detections are precomputed and bundled
  (`data/KITTI/detection/pointrcnn_*`), so no inference is needed either.
- Depends on the author's toolbox `Xinshuo_PyToolbox` (separate GitHub repo, pinned to 1918b9e in the image).
- `data/KITTI/tracking` is a tracked symlink to `/mnt/nas/xinshuo/...` (dangling outside the authors' lab).
  The README's "quick demo ... does not require you to download any dataset" is not true: `main.py` needs
  `tracking/training/oxts/<seq>.txt` (ego motion) and lists `tracking/training/image_02/<seq>/` for the frame range.
- Ground truth for the val split is bundled in `scripts/KITTI/label/`.
- The code is the Feb 2022 refactor; `docs/KITTI.md` states its numbers are higher than the IROS 2020 paper.
- No upstream Dockerfile. No ROS (a ROS port exists in a separate repo, not used).

## Steps

1. Read README, docs/INSTALL.md, docs/KITTI.md, `main.py`, `AB3DMOT_libs/utils.py`. Found the dangling
   `data/KITTI/tracking` symlink and the oxts/image_02 requirement.
2. Checked `https://s3.eu-central-1.amazonaws.com/avg-kitti/data_tracking_{oxts,calib,label_2}.zip`: HTTP 200,
   no registration. Downloaded `data_tracking_oxts.zip` (8.4 MB, sha256 0b93e47a...). oxts line counts equal the
   number of frames (seq 0001: 447 lines; labels go to frame 446; the seqmap's last column is exclusive).
3. Wrote `docker/prepare_kitti.sh` (build time): removes the symlink, extracts oxts, copies calib from the bundled
   `data/KITTI/mini/training/calib`, and creates one empty `NNNNNN.png` per oxts line for the 11 val sequences
   (images are only opened when `vis: true`). First version read the seqmap without handling its missing final
   newline (10 of 11 sequences); fixed.
4. Dockerfile on `python:3.6-slim-buster` (README: Ubuntu 18.04, Python 3.6). First build failed:
   `E: The repository 'http://security.debian.org/debian-security buster/updates Release' does not have a Release file.`
   -> sources rewritten to archive.debian.org. Upstream `requirements.txt` installed as pinned (numba 0.43.1 with
   llvmlite 0.32.1 and numpy 1.19.5 works, despite the odd pairing), plus scipy 1.5.4, scikit-image 0.17.2,
   scikit-video 1.1.11, terminaltables 3.1.0 for the toolbox. Build about 2 min, `MAKEFLAGS=-j3`; all runs with
   `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`.
5. First tracking run: worked but only 25/33/373 FPS with sys time 10m50s > user time -> BLAS thread
   oversubscription on tiny matrices. `OMP_NUM_THREADS=1` etc. in the demo: 122/132/1093 FPS (docs: 108.7/119.2/980.7).
6. `docker/run_demo.sh` runs in an output dir (`$AB3DMOT_OUT` or `mktemp -d`) with symlinks to configs/data/scripts
   since upstream paths are relative to the cwd. `combine_trk_cat.py` resolves `<repo>/results` from its own
   real path (`AssertionError: error` in `find_all_frames` when results were elsewhere) -> the demo symlinks
   `/ab3dmot/results` to the output dir.
7. `evaluate.py` writes `summary_<class>_average_eval3D.txt` with no IoU threshold in the name, so 3D 0.25 and
   3D 0.5 overwrite each other; the demo copies them to `<sha>_<dim>_<thres>/` after each run.
   `docker/check_metrics.py` parses the best-threshold block and sAMOTA and compares with docs/KITTI.md
   (tolerance 0.015 for rounded percentages, exact for counts).
8. Full default run (non-root user `ab3dmot`, no mount): PASS in 8m19s (tracking ~70 s, evaluation ~7 min).
   pyflakes clean on `check_metrics.py`.

## Result

```
[demo] step 1/3: tracking (main.py --dataset KITTI --split val --det_name pointrcnn)
KITTI,         pointrcnn_Car_val:   32 seconds for  3908 frames or  121.9 FPS, metric is giou_3d = -0.20
KITTI,  pointrcnn_Pedestrian_val:   30 seconds for  3908 frames or  132.0 FPS, metric is giou_3d = -0.40
KITTI,     pointrcnn_Cyclist_val:    4 seconds for  3908 frames or 1092.5 FPS, metric is dist_3d = -2.00
Done!
[demo] step 2/3: KITTI evaluation (scripts/KITTI/evaluate.py)
[demo] step 3/3: compare with docs/KITTI.md
[check] eval3D IoU 0.25 car        sAMOTA=93.34 MOTA=86.47 MOTP=79.40 IDS=0 FRAG=15 FP=368 FN=766 -> match
[check] eval3D IoU 0.25 pedestrian sAMOTA=82.73 MOTA=73.86 MOTP=67.58 IDS=4 FRAG=62 FP=589 FN=1965 -> match
[check] eval3D IoU 0.25 cyclist    sAMOTA=93.78 MOTA=84.79 MOTP=77.23 IDS=1 FRAG=3 FP=114 FN=90 -> match
[check] eval3D IoU 0.5  car        sAMOTA=92.57 MOTA=84.81 MOTP=79.82 IDS=0 FRAG=49 FP=456 FN=817 -> match
[check] eval3D IoU 0.5  pedestrian sAMOTA=77.68 MOTA=68.19 MOTP=68.55 IDS=2 FRAG=132 FP=888 FN=2223 -> match
[check] eval3D IoU 0.5  cyclist    sAMOTA=92.05 MOTA=83.38 MOTP=77.52 IDS=1 FRAG=5 FP=124 FN=99 -> match
[check] eval3D IoU 0.7  car        sAMOTA=74.96 MOTA=62.48 MOTP=82.64 IDS=0 FRAG=173 FP=1065 FN=2079 -> match
[check] eval2D IoU 0.5  car        sAMOTA=93.08 MOTA=85.98 MOTP=86.95 IDS=2 FRAG=25 FP=394 FN=779 -> match
[check] eval2D IoU 0.5  pedestrian sAMOTA=69.70 MOTA=60.41 MOTP=67.18 IDS=119 FRAG=477 FP=1075 FN=2681 -> match
[check] eval2D IoU 0.5  cyclist    sAMOTA=91.62 MOTA=83.01 MOTP=85.55 IDS=0 FRAG=7 FP=130 FN=99 -> match
[check] 10 class/setting rows compared with docs/KITTI.md
[demo] RESULT: PASS
```

## How to reproduce

```bash
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/xinshuoweng__AB3DMOT.git
cd xinshuoweng__AB3DMOT
docker build -t osrr/xinshuoweng__ab3dmot:demo .          # downloads the 8 MB KITTI oxts archive
docker run --rm --cpus=3 osrr/xinshuoweng__ab3dmot:demo     # ~8 min on 3 CPUs, ends with [demo] RESULT: PASS
# keep the result folders (container user has uid 1000):
mkdir -p <out> && docker run --rm -v <out>:/out -e AB3DMOT_OUT=/out osrr/xinshuoweng__ab3dmot:demo
```

## Limitations / notes

- The reproduced numbers are those of the current (2022) code in `docs/KITTI.md`; the authors state they are
  higher than the IROS 2020 paper's tables, so the paper's exact table was not reproduced (no tag/commit of the
  2020 code was tried).
- Test split tracking works (`main.py --split test`) only with test oxts/calib; the image only prepares the val
  tree. Test evaluation needs the KITTI server anyway.
- `scripts/post_processing/visualization.py` (README quick demo, 3rd step) needs real KITTI camera images
  (15 GB archive) and was not run; the image holds empty placeholders instead.
- nuScenes path not tried (needs the nuScenes dataset and devkit).
- Upstream `requirements.txt` pairs numba 0.43.1 with llvmlite 0.32.1; it installs and runs with numpy 1.19.5.
- CPU only; no GPU path exists or is needed.

## Reviewer note (2026-12-16)

Downgraded from success to partial. The demo reproduces all 10 rows of the authors' `docs/KITTI.md` table exactly. That table comes from the 2022 refactored code, and the authors say its numbers are higher than the IROS 2020 paper's. The paper's own tables were not compared, and the 2020 code was not run. The visualization step, the test split and nuScenes were also not run.
