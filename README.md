# tileops-mars

[中文版](README_CN.md)

## 1. Overview

**TileOPs** is a spec-driven LLM operator library: YAML specs define operator interfaces and
workloads, accompanied by pytest tests and roofline benchmarks. This repository is the
**Mars HTHPCC (hpcc) source port** of TileOPs: it keeps the spec-driven operator shape, the
device path lands on the tilelang hpcc backend (hpcc toolchain: the `htcc` compiler), and
compilation plus functional verification have been completed on real Mars GPUs.

> Upstream: [tile-ai/TileOPs](https://github.com/tile-ai/TileOPs) (MIT).

### Versions

| Branch | Upstream version | Highlights |
|---|---|---|
| `main` | 0.1.0 | Single version line: binary-arithmetic / reduction (argreduce) operator suite verified on real Mars GPUs |

> The version line and release identifiers (including the SDK version) live in
> [AGENTS.md](AGENTS.md) and the git tags; this section records upstream versions only.

## 2. Features

**Supported**:

1. Spec-driven operator definition / test / benchmark shape (YAML spec + pytest + roofline benchmarks);
2. Runtime stack: TileOPs → tilelang hpcc backend (paired with the
   [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) source build) → HPCC SDK
   toolchain (`htcc`) → Mars GPU;
3. Binary-arithmetic and reduction (argreduce) operator suites verified on real Mars GPUs
   (coverage in Section 3);
4. Device architecture auto-detected via `hpccinfo`; JIT cache isolatable via
   `TILELANG_CACHE_DIR`.

**Unsupported / known limitations**:

1. Real-card verification covers only the binary-arithmetic / reduction suites; the remaining
   operator families are upstream implementations as-is, without dedicated real-card
   verification (documented honestly);
2. Quantization operators are not dedicatedly verified / benchmarked (documented honestly);
3. The runtime stack strongly depends on tilelang-mars and the paired `apache-tvm-ffi`; a
   version mismatch causes JIT/ABI issues;
4. Autotune "full" cases rely on the on-disk autotune-result cache; first-run / rebuild
   behavior follows the whitelist mechanism (see [AGENTS.md](AGENTS.md)).

## 3. Capabilities

Core capabilities:

1. Spec-defined operators are JIT-compiled and executed via the tilelang hpcc backend
   (forward outputs compared against the torch reference);
2. Operator test suites and roofline benchmarks ship with the library;
3. Backend target registration / dispatch API supports multi-device extension.

**Test coverage** (lists in [mars/reports/](mars/reports/); per-item data and methods in
[AGENTS.md](AGENTS.md), Section 6):

| Category | Conclusion |
|---|---|
| Operators | binary_arith + argreduce full spec surface **13/13** verified on real cards (273 cases) |
| Function APIs | Public API names **42/42** resolvable; registration / dispatch / manifest contract tests **111 passed**; execution entry verified via the real-card suite |

## 4. Prompt

Copy the prompt below to an AI agent (full version and constraints:
[mars/PROMPT.md](mars/PROMPT.md)):

```text
Deploy TileOPs on a Mars HTHPCC real-card machine: install dependencies into a venv offline
(torch/tilelang are provided by mars-ecosystem wheels), install this repo with
pip install --no-deps --no-build-isolation -e .; after exporting HPCC_PATH, run
bash mars/tests/run_all.sh for one-click verification (compile-chain smoke + operator suite
+ API contracts).
```

## 5. Build

Prerequisites: a Python ≥ 3.12 venv + mars-build torch + tilelang-mars source-build wheel +
paired `apache-tvm-ffi` (installed offline with `--no-index`; see Section 8 Requirements).

```bash
python3.12 -m venv ~/tileops-venv && source ~/tileops-venv/bin/activate
./mars/scripts/install_deps.sh <wheel-dir>     # or: pip install --no-deps --no-build-isolation -e .
```

> Full build environment, dependencies, and real-machine notes: see
> [AGENTS.md](AGENTS.md).

## 6. Verification

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
bash mars/tests/run_all.sh        # one-click: compile-chain smoke + operator suite + API contracts (RUN_BENCH=1 adds roofline benchmarks)
```

> Test conditions: real Mars GPU (pick an idle card via `CUDA_VISIBLE_DEVICES`; confirm with
> `ht-smi` before running); `LD_LIBRARY_PATH` must include the SDK MPI/runtime library paths;
> `HPCC_PATH` must be effective before importing torch.

## 7. Run (Demo)

1. The run entry is the operator test suite and demo: spec-defined operators are JIT-compiled
   and executed via the tilelang hpcc backend; a minimal runnable example lives in
   [mars/tests/test_compile_chain.py](mars/tests/test_compile_chain.py);
2. Upstream documentation and roofline-benchmark notes: see the upstream project docs and
   [AGENTS.md](AGENTS.md);
3. Operator performance: the roofline benchmark surface (argreduce) is optional
   (`RUN_BENCH=1`); performance figures are recorded in [AGENTS.md](AGENTS.md).

## 8. Requirements

1. **Hardware**: Mars GPU;
2. **Software baseline**: HTHPCC SDK ≥ 3.10.2.6 (`HPCC_PATH`, default `/opt/hpcc`);
   Linux x86_64; Python ≥ 3.12;
3. **Key dependencies** (exact versions locked in
   [mars/requirements.txt](mars/requirements.txt); installer
   [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)):

| Dependency | Version | Source |
|---|---|---|
| torch | 2.13.0 (mars build) | [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars) |
| tilelang | 0.1.13 (hpcc backend) | [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) |
| apache-tvm-ffi | 0.1.11 (paired) | [tvm-ffi-mars](https://github.com/mzyuan-metax/tvm-ffi-mars) |

## 9. Releases

1. Each version is released as a git tag (source release; install directly with
   `pip install -e .`; no prebuilt wheel attached) — see the
   [Releases](https://github.com/mzyuan-metax/tileops-mars/releases) page; tag `v0.1.0` and
   its Release are in place;
2. License and citation: see [LICENSE](LICENSE) (MIT); if this work helps your research,
   please cite the original work (citation info in the upstream repository).

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
