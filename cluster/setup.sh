#!/bin/bash
# Python for a cluster whose NVIDIA driver is older than 580: PyTorch 2.14 is the last one with CUDA 12.
# Run it once where there is internet. Everything lands next to the code: ../venv, ../raw, ../data
set -e
cd "$(dirname "$0")/../.."
[ -d venv ] || python3 -m venv venv
. venv/bin/activate
pip install -q --no-cache-dir torch==2.14.0 torchvision --index-url https://download.pytorch.org/whl/cu126
grep -vE '^(torch|torchvision)==' code/requirements.txt > requirements-cluster.txt
pip install -q --no-cache-dir -r requirements-cluster.txt pytest
python -c "import torch, torchvision, transformers; print('SETUP DONE', torch.__version__, torchvision.__version__, transformers.__version__)"
