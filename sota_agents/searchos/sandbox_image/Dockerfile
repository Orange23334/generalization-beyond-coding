# The sandbox image for SearchOS: python:3.12-slim plus the Chromium that SearchOS's access skills drive.
#
# Upstream's install.sh (default profile "access", with the browser) runs `pip install -e ".[access]"` and then
# `python -m playwright install chromium`. The Python half lives in the agent's own environment
# (requirements.lock: playwright 1.63.0 among the [access] extras), which is mounted into the sandbox. The
# browser half lives HERE, because the operating system of the sandbox is this image. The browser build must
# match the environment's playwright, so the same version installs it; the pip package is removed again, since
# the sandbox runs the agent environment's interpreter, not this image's.
# PLAYWRIGHT_BROWSERS_PATH is the variable searchos/skills/runtime/executor_runtime.py reads first and passes to
# the skill worker.
#
#     docker build -t searchos-sandbox:py312-chromium-pw1.63.0 sota_agents/searchos/sandbox_image
FROM python@sha256:78387bc3881b8273120a12ebe6c1ab22b018ccc2c9adf565ae1ac9b536e184ea
RUN pip install --no-cache-dir playwright==1.63.0 \
 && PLAYWRIGHT_BROWSERS_PATH=/ms-playwright playwright install --with-deps chromium \
 && pip uninstall -y playwright greenlet pyee \
 && rm -rf /var/lib/apt/lists/* \
 && chmod -R a+rX /ms-playwright
ENV PLAYWRIGHT_BROWSERS_PATH=/ms-playwright
