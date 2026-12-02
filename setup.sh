#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
export PIP_CACHE_DIR="$PWD/.cache/pip"
export UV_CACHE_DIR="$PWD/.cache/uv"
export UV_PYTHON_INSTALL_DIR="$PWD/.cache/python"
python3 -m venv .tools
.tools/bin/python -m pip install 'uv>=0.9,<1'
if ! .venv/bin/python -c 'import sys; sys.exit(sys.version_info[:2] != (3, 12))' 2>/dev/null; then
  .tools/bin/uv venv --python 3.12 --managed-python --clear .venv
fi
.tools/bin/uv pip install --python .venv/bin/python torch==2.9.1 --index-url https://download.pytorch.org/whl/cu128
.tools/bin/uv pip install --python .venv/bin/python -r requirements.txt
.venv/bin/python complete.py --download-only
.venv/bin/python complete.py --model midtrained --download-only
.venv/bin/python chat.py --download-only
