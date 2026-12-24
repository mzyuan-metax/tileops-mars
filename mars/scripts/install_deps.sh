#!/bin/bash
# install_deps.sh — tileops-mars 依赖安装（离线感知）
#
# 用法:
#   ./mars/scripts/install_deps.sh [wheel 目录]
#
# 真卡机（离线，无外网）：提供本地 wheel 目录，全部依赖 --no-index --find-links 安装；
# 未提供 wheel 目录时回退 pip 默认索引（仅在联网环境可用）。
# 前置：Python ≥ 3.12 的 venv 已激活（python/pip 指向该 venv）。
#
# mars 生态依赖（torch / tilelang / apache-tvm-ffi，含 +mars/+hpcc 本地版本段）
# 不在公共索引，必须由随附 wheel 或对应 *-mars 源码构建提供。
set -euo pipefail

WHEEL_DIR="${1:-}"
REPO_ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
REQ="$REPO_ROOT/mars/requirements.txt"

command -v python >/dev/null || { echo "error: python not found (activate a venv first)" >&2; exit 1; }

if [ -n "$WHEEL_DIR" ]; then
    echo "[install] offline mode: --no-index --find-links $WHEEL_DIR"
    pip install --no-index --find-links "$WHEEL_DIR" -r "$REQ"
else
    echo "[install] no wheel dir given; falling back to default index (online only)"
    pip install -r "$REQ"
fi

echo "[install] tileops-mars itself (editable, no deps, no build isolation)"
pip install --no-deps --no-build-isolation -e "$REPO_ROOT"

echo "[install] done. Runtime requires HPCC SDK:"
echo "  export HPCC_PATH=/opt/hpcc"
echo "  export LD_LIBRARY_PATH=\$HPCC_PATH/ompi/lib:\$HPCC_PATH/lib:\$LD_LIBRARY_PATH"
