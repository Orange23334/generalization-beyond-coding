# Run image for RARG inside the egress-control sidecar: python:3.12-slim with the two variables the NVIDIA
# container runtime keys on, so that the container gets the GPU when the Docker default runtime is `nvidia`.
# No new layer. Build:  docker build -t rarg-run:gpu-env sota_agents/rarg/image   and set RUN_IMAGE to the tag.
FROM python:3.12-slim
ENV NVIDIA_VISIBLE_DEVICES=0
ENV NVIDIA_DRIVER_CAPABILITIES=compute,utility
