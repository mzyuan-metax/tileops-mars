# tileops-mars 构建与验证指南（HPCC 栈）

## 1. 仓库概述

本仓库是 [TileOPs](https://github.com/tile-ai/TileOPs) **0.1.0** 面向 Mars HTHPCC（hpcc）
软件栈的适配版本，分发版本号 **`0.1.0+mars3.10.2.6`**（`pyproject.toml` 的
`[tool.setuptools_scm] fallback_version`，无 git 元数据构建时生效）。

TileOPs 是 spec 驱动的 LLM 算子库（YAML spec + 测试 + roofline 基准）。本适配的运行栈：
TileOPs → **tilelang hpcc 后端**（配对 `tilelang==0.1.13+mars3.10.2.6`，即
tilelang-mars 源码构建）→ HPCC SDK 工具链（`htcc`）→ Mars GPU。

> **Mars 版本**：`tileops0.1.0-hpcc3.10.2.6`。目标栈：hpcc（htcc 编译链 + hc_runtime）。
> 分支布局：`main`（唯一版本线，上游 0.1.0 移植基线 + 增量迭代）+ tag `v0.1.0`。

## 2. 迁移规则与工具

- 命名全部对齐目标栈口径（hpcc/mars/ht）；转换规则明细属运维知识、只留本地迁移技能
  （`mars-hpcc-convert` / `mars-hpcc-tileops`），不随仓库分发。
- **保留不译名**：`MXFP8`/`MXF8F6F4`（OCP MX 标准数据格式名）；CUDA 兼容 API 词
  （`cuda`/`threadIdx`/`__global__` 等）按上游语义保留。
- 厂商专属 CI/docker 配方不在树内；构建与验证以本文档为准。
- 上游文档：见 README 及 [tile-ai.github.io/TileOPs](https://tile-ai.github.io/TileOPs.github.io/)。

## 3. 目录结构

- 上游源码原始结构（`src/tileops/`、`tests/`、`benchmarks/`、`workloads/`、`docs/` 等）不重组；
- `mars/`——移植新增文件统一目录：`PROMPT.md`（完整提示词）、`requirements.txt`（依赖单一
  事实源）、`scripts/install_deps.sh`（离线感知安装）、`tests/`（测试代码，一键入口
  `run_all.sh`）、`reports/`（五类覆盖率清单）、`README.orig.md`（上游 README 备份）。

## 4. 构建指南

### 环境要求

- Linux x86_64；Python ≥ 3.12（实测 3.12.11）
- **torch**（mars 版，如 `2.13.0+mars3.10.2.6`；设备以 `cuda` 类型呈现）
- **tilelang `0.1.13+mars3.10.2.6`** + 配对的 `apache-tvm-ffi`（0.1.11+hpcc 或同系）
- 运行依赖：`cloudpickle`、`numpy`、`psutil`、`tqdm`、`typing-extensions`、
  `z3-solver`（`>=4.13,<4.15.5`）、`torch-c-dlpack-ext`、`pyyaml`
  （`ml-dtypes` 为可选路径依赖，实测 venv 未装不影响本仓套件）
- 测试依赖：`pytest`（attention 类 workload 另需 `einops`）
- **HPCC SDK**（`HPCC_PATH`，默认 `/opt/hpcc`）：`bin/hpccinfo`、`htgpu_llvm/bin/htcc`、
  `lib/libhcruntime.so`；**`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`**（tilelang 依赖
  `libmpi.so.40`）

### 安装（离线）

```bash
python3.12 -m venv ~/tileops-venv
# 全部依赖 --no-index --find-links <wheel 目录> 安装（torch/tilelang/运行依赖/pytest）
pip install --no-index --find-links <wheels> "tilelang==0.1.13+mars3.10.2.6" ...
# 本仓库（editable；--no-deps 因 tilelang 由 mars 生态供包，--no-build-isolation 离线）
pip install --no-deps --no-build-isolation -e .
```

`pyproject.toml` 的 `tilelang==0.1.13+mars3.10.2.6` pin 声明配对版本；实际安装走
`--no-deps`（tilelang 由 tilelang-mars 源码构建提供，不在公共索引）。

## 5. 已知问题与规避

- **Mars 版 torch 以 `HPCC_PATH` 门控 `USE_HPCC`**：`USE_HPCC = bool(os.getenv("HPCC_PATH"))`
  在 import torch 时求值——测试脚本必须**先 export HPCC_PATH 再 import torch**
  （`mars/tests/` 各文件头与 `run_all.sh` 已固化该顺序）。
- **JIT 缓存串扰**：不同 tilelang 构建共用 `~/.tilelang/cache` 会串扰；以
  `TILELANG_CACHE_DIR=/path/to/cache` 隔离（`run_all.sh` 默认 `/tmp/tileops-cache`）。
- **tilelang import 依赖 `libmpi.so.40`**：`LD_LIBRARY_PATH` 缺 `$HPCC_PATH/ompi/lib` 时
  `import tilelang` 直接 OSError——运行脚本必须先补该路径。
- 调优（autotune）类 full 档用例依赖调优结果磁盘缓存，首跑/换构建时行为见白名单机制
  （`tests/xfail_whitelist.py`）。
- torch 原生算子 oracle 注意 TF32 伪差（~1e-3 级）：binary_arith/argreduce 套件以 fp32
  参考 + 分 dtype 容差对拍，未复现该伪差误报。

## 6. 验证状态

### 真卡实测（Mars GPU）

- 编译链冒烟（tilelang hpcc 后端 → htcc → Mars GPU，最小 kernel 对拍）：**通过**
  （`mars/tests/test_compile_chain.py`，2/2；max_abs_err=0.0）。
- `tests/ops/test_binary_arith.py` + `tests/ops/test_argreduce.py`（tilelang-mars 源码构建
  wheel 支撑下）：**271 passed / 1 xfailed / 1 xpassed**（273 项）。
- API 契约（CPU）：`tests/test_public_api.py` + `tests/test_check_api_compat.py` +
  `tests/test_backend.py`：**111 passed**（62 + 49）。
- 公共 API 名称解析实测：**42/42**（tileops 顶层 26 + backend 扩展 9 + manifest 7）。
- 运行栈强依赖 tilelang-mars 与配对 `apache-tvm-ffi`，版本错配会引发 JIT/ABI 问题。

### 测试覆盖明细

| 类别 | 清单 | 结论 |
|---|---|---|
| 算子 | [mars/reports/ops-coverage.md](mars/reports/ops-coverage.md) | binary_arith + argreduce **13/13** spec 实例真卡对拍通过 |
| 函数 API | [mars/reports/api-coverage.md](mars/reports/api-coverage.md) | 公共 API **42/42** 可解析；契约测试 111 项通过；执行入口真卡验证 |

- 复现入口：`bash mars/tests/run_all.sh`（阶段 1 编译链冒烟 → 阶段 2 算子套件 → 阶段 3
  API 契约；`RUN_BENCH=1` 追加 roofline 基准）。测试条件与 GPU 纪律见 README「验证」节
  与本文件第 4/5 节。
- 覆盖矩阵规模：算子面 13 spec 实例 ×（dtype × shape × dim 参数化）共 273 项用例；
  spec 注册面：manifest 25 个 YAML 共 **206 条 spec 条目**（全部 `status: implemented`，
  为上游元数据口径），本仓真卡验证面 = binary_arith + argreduce 两条 spec 文件面。

### roofline 基准面

- 基准入口：`benchmarks/ops/bench_argreduce.py`（latency/TFLOPS/DRAM 带宽 vs torch
  eager/inductor 参考；flag_gems 基线行在基线库缺席时带原因跳过）。
- **复测结果（2026-12-24，真机）**：`12 passed`（argmax/argmin × 6 workload）。
  环境适配：torch-compile（inductor）基线在 hpcc 栈不可用（设备以 `cuda` 类型呈现但无
  Triton）——`workloads/device.py:torch_compile_unavailable` 已修复为 hpcc 设备按常规探测，
  基线行带原因剔除而非炸测；flag_gems 未安装 → 相应行跳过。
- **性能口径**（device_busy_ms，tileops vs torch-ref，events 计时 + L2 flush）：

  | workload | dtype | tileops | torch-ref |
  |---|---|---|---|
  | (4, 102400) argmax 末轴 | fp16 | 16.60 | 0.063 |
  | (2048, 4096) argmax 末轴 | fp16 | 9.04 | 0.060 |
  | (4, 128, 4096) argmax 非末轴 3D | fp16 | 0.061 | 0.067 |
  | (4, 128256) argmax 末轴 fp32（lm-head 形态） | fp32 | 64.79 | 0.087 |

  非末轴 3D 形态与 torch 参考相当；**末轴归约形态 tileops 实现延迟显著高于 torch eager
  参考**（kernel 配置 block_m=1/tile_n=10240/threads=128 未调优面）——如实记录为性能
  现状，正确性不受影响（功能对拍 271 项全过）；调优列为后续项（Projects plan）。
- 报告产物 `profile_run.log` 由基准会话自动生成（不入库）。

## 7. 已知限制/边界

- 真卡验证范围为二元算术/归约套件——**其余算子族（norm/gemm/attention/quantization 等
  19 族）为上游实现原样，未专项真卡验证**（有意裁剪验证面，非代码缺口；调用方须知）。
- 量化算子未专项验证/未基准（如实标注）。
- 运行栈版本配对是硬约束：tilelang pin 为精确版本，换 SDK 需同步重建配对 tilelang-mars
  并重跑本套件作门禁。
- 无 CLI / 服务 / Web 界面（库形态项目，不建对应覆盖清单）。

## 8. 相关技能

- `mars-hpcc-tileops`（本项目专属口径）
- `mars-hpcc-tilelang`（直接上游：tilelang hpcc 后端配对）
- `mars-hpcc-offline-build`（离线真卡编译运行底座）
- `mars-hpcc-github`（仓库/发布规范）
