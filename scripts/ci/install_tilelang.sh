#!/usr/bin/env bash
# Install the tilelang stack that the `hpcc` backend kernels compile with.
#
# On the Mars HTHPCC (hpcc) stack, tilelang is distributed as +hpcc local-version
# wheels, ABI-coupled as a pair:
#
#   tilelang==0.1.13+hpcc          kernel compiler (hpcc target)
#   apache-tvm-ffi==0.1.11+hpcc    FFI runtime (must sit inside tilelang's declared range)
#
# Sourcing modes (run inside the target virtualenv):
#   * index (default): pip from the HPCC package index; override with HPCC_PYPI_INDEX.
#   * air-gapped:      HPCC_WHEEL_DIR=/path/to/wheels installs both wheels with
#                      --no-deps; pre-install torch / pyyaml / etc. in the venv first.
#
# Examples:
#   scripts/ci/install_tilelang.sh
#   HPCC_WHEEL_DIR=$HOME/pkgs/tilelang-wheels scripts/ci/install_tilelang.sh
set -euo pipefail

HPCC_PYPI_INDEX="${HPCC_PYPI_INDEX:-https://repos.mars-tech.com/r/hpcc-pypi/simple}"
HPCC_PYPI_HOST="$(printf '%s' "$HPCC_PYPI_INDEX" | sed -E 's#https?://([^/]+)/.*#\1#')"
HPCC_WHEEL_DIR="${HPCC_WHEEL_DIR:-}"

TILELANG_VERSION="${TILELANG_VERSION:-0.1.13+hpcc}"
TVM_FFI_VERSION="${TVM_FFI_VERSION:-0.1.11+hpcc}"

if [[ -n "$HPCC_WHEEL_DIR" ]]; then
  pip_opts=(--no-index --find-links "$HPCC_WHEEL_DIR" --no-deps)
else
  pip_opts=(-i "$HPCC_PYPI_INDEX" --trusted-host "$HPCC_PYPI_HOST")
fi

python3 -m pip install "${pip_opts[@]}" \
  "apache-tvm-ffi==$TVM_FFI_VERSION" \
  "tilelang==$TILELANG_VERSION"

python3 - <<'PY'
from importlib.metadata import version
import tilelang  # noqa: F401
print("tilelang", version("tilelang"), "| apache-tvm-ffi", version("apache-tvm-ffi"), "-> OK")
PY