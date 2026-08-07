#!/bin/sh
set -eu

PROJECT_ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
FFMPEG_PREFIX=${PRIVACY_QC_FFMPEG_PREFIX:-"$PROJECT_ROOT/.local/ffmpeg-8.1.2"}
UV_CACHE_DIR=${UV_CACHE_DIR:-"$PROJECT_ROOT/.uv-cache"}
export UV_CACHE_DIR

"$PROJECT_ROOT/scripts/build_lgpl_ffmpeg.sh"

cd "$PROJECT_ROOT"
uv venv --python 3.13 --clear
uv pip install \
    --python "$PROJECT_ROOT/.venv/bin/python" \
    --refresh-package av \
    --no-binary av \
    --config-settings-package \
    "av:--global-option=--ffmpeg-dir=$FFMPEG_PREFIX" \
    --editable "$PROJECT_ROOT" \
    "pytest>=8.3,<9" \
    "ruff>=0.9,<1"

"$PROJECT_ROOT/.venv/bin/python" scripts/audit_video_runtime.py
"$PROJECT_ROOT/scripts/fetch_face_models.sh"
"$PROJECT_ROOT/.venv/bin/python" scripts/audit_identity_runtime.py --require-models
