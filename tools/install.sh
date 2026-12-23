#!/usr/bin/env bash
# Install Mira Action and the RoboTwin evaluation dependencies in the active environment.
set -euo pipefail
cd "$(dirname "$0")/.."

python -m pip install -e '.[sim]'
python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@v0.3.3'
python tools/prepare_renderer.py
python -m pip check
