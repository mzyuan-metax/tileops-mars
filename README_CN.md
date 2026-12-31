# tileops-mars

[English](README.md)

## 1. 概述

**TileOPs** 是 spec 驱动的 LLM 算子库：以 YAML spec 定义算子接口与 workload，配套 pytest
测试与 roofline 基准。本仓是 TileOPs 的 **Mars HTHPCC（hpcc）源码移植版**：保持 spec 驱动的
算子形态，设备路径经 tilelang hpcc 后端落地（hpcc 工具链：`htcc` 编译器），并已在真实 Mars
GPU 上完成编译与功能验证。

> 上游源：[tile-ai/TileOPs](https://github.com/tile-ai/TileOPs)（MIT）。

### 版本

| 分支 | 上游版本 | 特性要点 |
|---|---|---|
| `main` | 0.1.0 | 唯一版本线：二元算术/归约（argreduce）算子套件真卡验证通过 |

> 版本线与发布标识（含 SDK 版本）见 [AGENTS.md](AGENTS.md) 与 git tag；本节只记上游版本。

## 2. 特性

**支持**：

1. spec 驱动的算子定义/测试/基准形态（YAML spec + pytest + roofline 基准）；
2. 运行栈：TileOPs → tilelang hpcc 后端（配对
   [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) 源码构建）→ HPCC SDK
   工具链（`htcc`）→ Mars GPU；
3. 二元算术与归约（argreduce）算子套件真卡验证通过（覆盖率见第 3 节）；
4. 设备架构经 `hpccinfo` 自动探测；JIT 缓存可经 `TILELANG_CACHE_DIR` 隔离。

**不支持 / 已知限制**：

1. 真卡验证面限于二元算术/归约套件；其余算子族为上游实现原样，未专项真卡验证（如实标注）；
2. 量化算子未专项验证/未基准（如实标注）；
3. 运行栈强依赖 tilelang-mars 与配对 `apache-tvm-ffi`，版本错配会引发 JIT/ABI 问题；
4. 调优（autotune）类 full 档用例依赖调优结果磁盘缓存，首跑/换构建行为见白名单机制
   （见 [AGENTS.md](AGENTS.md)）。

## 3. 功能

核心功能：

1. spec 定义的算子经 tilelang hpcc 后端 JIT 编译执行（前向对拍 torch 参考）；
2. 算子测试套件与 roofline 基准随库提供；
3. 后端目标注册/派发 API 支撑多设备扩展。

**测试覆盖情况**（清单见 [mars/reports/](mars/reports/)，逐项数据与方法见
[AGENTS.md](AGENTS.md) 第 6 节）：

| 类别 | 结论 |
|---|---|
| 算子 | binary_arith + argreduce 全 spec 面 **13/13** 真卡对拍通过（273 项用例） |
| 函数 API | 公共 API **42/42** 名称可解析；注册/派发/manifest 契约测试 **111 项通过**；执行入口经真卡套件验证 |

## 4. 提示词

将以下提示词复制给 AI agent（完整版与约束见
[mars/PROMPT.md](mars/PROMPT.md)）：

```text
把 TileOPs 部署到 Mars HTHPCC 真卡机：venv 离线安装依赖（torch/tilelang 由 mars 生态
wheel 提供），pip install --no-deps --no-build-isolation -e . 安装本仓；
export HPCC_PATH 后运行 bash mars/tests/run_all.sh 一键验证（编译链冒烟 + 算子套件 + API 契约）。
```

## 5. 编译

前置条件：Python ≥ 3.12 venv + Mars 版 torch + tilelang-mars 源码构建 wheel + 配对
`apache-tvm-ffi`（离线 `--no-index` 安装，见第 8 节 Requirements）。

```bash
python3.12 -m venv ~/tileops-venv && source ~/tileops-venv/bin/activate
./mars/scripts/install_deps.sh <wheel 目录>     # 或：pip install --no-deps --no-build-isolation -e .
```

> 完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 6. 验证

```bash
export HPCC_PATH=/opt/hpcc
export LD_LIBRARY_PATH=$HPCC_PATH/ompi/lib:$HPCC_PATH/lib:$LD_LIBRARY_PATH
bash mars/tests/run_all.sh        # 一键：编译链冒烟 + 算子套件 + API 契约（RUN_BENCH=1 追加 roofline 基准）
```

> 测试条件：Mars GPU 真卡（`CUDA_VISIBLE_DEVICES` 指定空闲卡，运行前 `ht-smi` 确认）；
> `LD_LIBRARY_PATH` 须含 SDK 的 MPI/运行库路径；`HPCC_PATH` 先于 import torch 生效。

## 7. 运行（Demo）

1. 运行入口即算子测试套件与 Demo：spec 定义的算子经 tilelang hpcc 后端 JIT 编译执行；
   最小可运行示例见
   [mars/tests/test_compile_chain.py](mars/tests/test_compile_chain.py)；
2. 上游文档与 roofline 基准说明：见上游项目文档与 [AGENTS.md](AGENTS.md)；
3. 算子性能：roofline 基准面（argreduce）可选运行（`RUN_BENCH=1`），性能口径记录于
   [AGENTS.md](AGENTS.md)。

## 8. Requirements

1. **硬件**：Mars GPU；
2. **软件门槛**：HTHPCC SDK ≥ 3.10.2.6（`HPCC_PATH`，默认 `/opt/hpcc`）；Linux x86_64；
   Python ≥ 3.12；
3. **关键依赖**（精确版本锁定在
   [mars/requirements.txt](mars/requirements.txt)，安装脚本
   [mars/scripts/install_deps.sh](mars/scripts/install_deps.sh)）：

| 依赖 | 版本 | 来源 |
|---|---|---|
| torch | 2.13.0（mars 构建） | [pytorch-mars](https://github.com/mzyuan-metax/pytorch-mars) |
| tilelang | 0.1.13（hpcc 后端） | [tilelang-mars](https://github.com/mzyuan-metax/tilelang-mars) |
| apache-tvm-ffi | 0.1.11（配对） | [tvm-ffi-mars](https://github.com/mzyuan-metax/tvm-ffi-mars) |

## 9. Release 情况

1. 各版本以 git tag 发布（源码发布，`pip install -e .` 直装，不附预编译 wheel）——见
   [Releases](https://github.com/mzyuan-metax/tileops-mars/releases) 页；tag `v0.1.0`
   及其 Release 在案；
2. 许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作
   （引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
