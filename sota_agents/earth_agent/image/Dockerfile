# Optional run image for Earth-Agent inside the egress-control sidecar: python:3.12-slim plus the two system
# libraries OpenCV needs (libGL, libglib). In plain python:3.12-slim, the image the recipe names by default, the tools
# that import cv2 (for example count_skeleton_contours) fail with
# "libGL.so.1: cannot open shared object file". See NOTES.md, "Checks against silent failures".
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/*
