#!/bin/bash
# run_all.sh — tileops-mars 功能测试一键入口
#
# 运行条件（条件注释）：
# - 真机：Mars GPU（hpcc 栈）+ HPCC SDK（HPCC_PATH，默认 /opt/hpcc）；
# - venv：已按 mars/requirements.txt 安装依赖（python -m pytest 可用）；
# - GPU 纪律：运行前 ht-smi 确认卡空闲；共享机建议经锁排队，例如
#     flock -w 7200 /path/to/.gpu-test.lock bash mars/tests/run_all.sh
# - HPCC_PATH 先于 import torch 生效（Mars torch USE_HPCC 门控）——本脚本 shell 层先行 export；
# - LD_LIBRARY_PATH 须含 $HPCC_PATH/ompi/lib（tilelang 依赖 libmpi.so.40）。
#
# 阶段：
#   1. 编译链冒烟（tilelang hpcc 后端 → htcc → Mars GPU）   mars/tests/test_compile_chain.py
#   2. 算子套件（binary_arith + argreduce 全 spec 面，vs torch 参考对拍）
#   3. API 契约（公共 API 面 / spec manifest 装载，CPU）
#   4. roofline 基准（可选，RUN_BENCH=1 启用；argreduce vs torch eager/inductor）
#
# 环境变量：
#   CUDA_VISIBLE_DEVICES  目标卡（默认 1）
#   TILELANG_CACHE_DIR    JIT 缓存目录（默认 /tmp/tileops-cache；换构建时建议隔离）
#   RUN_BENCH=1           追加阶段 4（roofline 基准，耗时较长）
set -uo pipefail

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../.." && pwd)"
cd "$REPO_ROOT"

export HPCC_PATH="${HPCC_PATH:-/opt/hpcc}"
export LD_LIBRARY_PATH="$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:${LD_LIBRARY_PATH:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-1}"
export TILELANG_CACHE_DIR="${TILELANG_CACHE_DIR:-/tmp/tileops-cache}"
export PYTHONDONTWRITEBYTECODE=1

PY="${PY:-python}"
FAIL=0

echo "==== [1/3] 编译链冒烟（tilelang hpcc → htcc → Mars GPU）===="
"$PY" -m pytest mars/tests/test_compile_chain.py -q -p no:cacheprovider || FAIL=1

echo "==== [2/3] 算子套件（binary_arith + argreduce）===="
"$PY" -m pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py \
    -q -p no:cacheprovider || FAIL=1

echo "==== [3/3] API 契约（公共 API / spec manifest，CPU）===="
"$PY" -m pytest tests/test_public_api.py tests/test_check_api_compat.py tests/test_backend.py \
    -q -p no:cacheprovider || FAIL=1

if [ "${RUN_BENCH:-0}" = "1" ]; then
    echo "==== [4] roofline 基准（argreduce，可选面）===="
    "$PY" -m pytest benchmarks/ops/bench_argreduce.py -q -p no:cacheprovider \
        || echo "[bench] 基准存在失败/跳过——性能口径见 AGENTS.md（基线库缺席时相应行带原因跳过）"
fi

if [ "$FAIL" = "0" ]; then
    echo "==== ALL PHASES PASSED ===="
else
    echo "==== SOME PHASE FAILED ====" >&2
    exit 1
fi
