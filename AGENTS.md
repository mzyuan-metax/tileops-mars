# tileops-mars 构建与验证指南（HPCC 栈）

本仓库是 [TileOPs](https://github.com/tile-ai/TileOPs) **0.1.0** 面向 Mars HTHPCC（hpcc）
软件栈的适配版本，分发版本号 **`0.1.0+mars3.10.2.6`**（`pyproject.toml` 的
`[tool.setuptools_scm] fallback_version`，无 git 元数据构建时生效）。

TileOPs 是 spec 驱动的 LLM 算子库（YAML spec + 测试 + roofline 基准）。本适配的运行栈：
TileOPs → **tilelang hpcc 后端**（配对 `tilelang==0.1.13+mars3.10.2.6`，即
tilelang-mars 源码构建）→ HPCC SDK 工具链（`htcc`）→ Mars GPU。
本文档描述安装、测试过程与已知边界。

> **Mars 版本**：`tileops0.1.0-hpcc3.10.2.6`。

## 环境要求

- Linux x86_64；Python ≥ 3.12（实测 3.12）
- **torch**（mars 版，如 `2.13.0+mars3.10.2.6`；设备以 `cuda` 类型呈现）
- **tilelang `0.1.13+mars3.10.2.6`** + 配对的 `apache-tvm-ffi`（0.1.11+hpcc 或同系）
- 运行依赖：`cloudpickle`、`ml-dtypes`、`numpy`、`psutil`、`tqdm`、`typing-extensions`、
  `z3-solver`（`>=4.13,<4.15.5`）、`torch-c-dlpack-ext`、`pyyaml`
- 测试依赖：`pytest`（attention 类 workload 另需 `einops`）
- **HPCC SDK**（`HPCC_PATH`，默认 `/opt/hpcc`）：`bin/hpccinfo`、`htgpu_llvm/bin/htcc`、
  `lib/libhcruntime.so`；**`LD_LIBRARY_PATH` 须含 `$HPCC_PATH/ompi/lib`**（tilelang 依赖
  `libmpi.so.40`）

## 安装（离线）

```bash
python3.12 -m venv ~/tileops-venv
# 全部依赖 --no-index --find-links <wheel 目录> 安装（torch/tilelang/运行依赖/pytest）
pip install --no-index --find-links <wheels> "tilelang==0.1.13+mars3.10.2.6" ...
# 本仓库（editable；--no-deps 因 tilelang 由 mars 生态供包，--no-build-isolation 离线）
pip install --no-deps --no-build-isolation -e .
```

`pyproject.toml` 的 `tilelang==0.1.13+mars3.10.2.6` pin 声明配对版本；实际安装走
`--no-deps`（tilelang 由 tilelang-mars 源码构建提供，不在公共索引）。

## 验证（真卡）

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
ht-smi    # 确认 GPU 空闲（多项目共享）
python -m pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q
```

- 设备架构探测：`tilelang/contrib/htcc.py` 调 `$HPCC_PATH/bin/hpccinfo` 取
  `Name: HTCORE\d+`；target `mcpu` 形如 `htcore1000` 时按数字解析（`1000 → "10.0" → htcore1000`）。
- **JIT 缓存隔离**：`TILELANG_CACHE_DIR=/path/to/cache` 可让不同 tilelang 构建各用各的
  缓存（共用 `~/.tilelang/cache` 时注意跨构建串扰）。
- 调优（autotune）类 full 档用例依赖调优结果磁盘缓存，首跑/换构建时行为见白名单机制
  （`tests/xfail_whitelist.py`）。
- **真卡实测结果**：tilelang-mars 源码构建 wheel（`tilelang==0.1.13+mars3.10.2.6`）
  支撑下，`tests/ops/test_binary_arith.py` + `tests/ops/test_argreduce.py`：
  **271 passed** / 1 xfailed / 1 xpassed。运行栈强依赖 tilelang-mars 与配对
  `apache-tvm-ffi`，版本错配会引发 JIT/ABI 问题；真卡验证范围为二元算术/归约
  套件——量化算子未专项验证/未基准（如实标注）。

## 迁移要点（改动前必读）

- 命名全部对齐目标栈口径（hpcc/mars/ht）；转换规则明细属运维知识、只留本地迁移技能。
- **保留不译名**：`MXFP8`/`MXF8F6F4`（OCP MX 标准数据格式名）；CUDA 兼容 API 词
  （`cuda`/`threadIdx`/`__global__` 等）按上游语义保留。
- 厂商专属 CI/docker 配方不在树内；构建与验证以本文档为准。
- 上游文档：见 README 下方及 [tile-ai.github.io/TileOPs](https://tile-ai.github.io/TileOPs.github.io/)。