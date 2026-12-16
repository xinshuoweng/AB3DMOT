# AB3DMOT (IROS 2020) - 3D Kalman filter + Hungarian 3D multi-object tracking, CPU only.
#
# Build:   docker build -t ab3dmot .
#
# Default run: tracks the bundled PointRCNN detections on the KITTI MOT val split
# (Car, Pedestrian, Cyclist; 11 sequences), evaluates with the bundled ground truth
# (3D IoU 0.25 / 0.5 / 0.7 and 2D IoU 0.5) and compares every metric with the
# table in docs/KITTI.md. Ends with "[demo] RESULT: PASS|FAIL".
#          docker run --rm ab3dmot
#
# Keep the result folders on the host (default: a fresh temporary directory):
#          docker run --rm -v "$PWD/out:/out" -e AB3DMOT_OUT=/out ab3dmot
#
# Other entry points (from the working directory /ab3dmot):
#          docker run --rm ab3dmot python3 main.py --dataset KITTI --split test --det_name pointrcnn
#          docker run --rm ab3dmot python3 scripts/KITTI/evaluate.py pointrcnn_val_H1 1 3D 0.25
#          (these write ./results inside the container; mount a volume to keep them)
#
# Data: the KITTI tracking GPS/IMU archive (data_tracking_oxts.zip, 8 MB, public
# S3 link, sha256-checked) is fetched at build time for ego-motion compensation;
# calibration, detections and val labels are bundled in the repo. Camera images are
# not needed (empty placeholders only give the frame range; see docker/prepare_kitti.sh).

FROM python:3.6-slim-buster

ARG TOOLBOX_COMMIT=1918b9e37ec5fb8148b8a089f226a4864d67b153

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MAKEFLAGS=-j3 \
    MPLBACKEND=Agg \
    PYTHONPATH=/ab3dmot:/opt/Xinshuo_PyToolbox

# buster is archived: point apt at archive.debian.org
RUN sed -i -e 's|deb.debian.org|archive.debian.org|g' -e 's|security.debian.org/debian-security|archive.debian.org/debian-security|g' -e '/buster-updates/d' /etc/apt/sources.list \
    && apt-get update && apt-get install -y --no-install-recommends \
        curl ca-certificates unzip libglib2.0-0 libsm6 libxext6 libxrender1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt \
    && pip install scipy==1.5.4 scikit-image==0.17.2 scikit-video==1.1.11 terminaltables==3.1.0

# the author's toolbox (xinshuo_io, xinshuo_miscellaneous, ...), pinned
RUN mkdir -p /opt/Xinshuo_PyToolbox \
    && curl -fsSL "https://github.com/xinshuoweng/Xinshuo_PyToolbox/archive/${TOOLBOX_COMMIT}.tar.gz" \
       | tar -xz --strip-components=1 -C /opt/Xinshuo_PyToolbox

COPY . /ab3dmot
WORKDIR /ab3dmot
RUN bash docker/prepare_kitti.sh /ab3dmot \
    && useradd -m -u 1000 ab3dmot && chown -R ab3dmot:ab3dmot /ab3dmot

USER ab3dmot
CMD ["bash", "docker/run_demo.sh"]
