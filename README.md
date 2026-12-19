# tileops-mars

## 概述

**TileOPs** 是 spec 驱动的 LLM 算子库：以 YAML spec 定义算子，配套测试与 roofline 基准。本仓是 TileOPs 的 **Mars HTHPCC（hpcc）源码移植版**：保持 spec 驱动的算子形态，设备路径经 tilelang hpcc 后端落地（hpcc 工具链：`htcc` 编译器），并已在真实 Mars GPU 上完成编译与功能验证。

> 上游源：[tile-ai/TileOPs](https://github.com/tile-ai/TileOPs)（MIT）。
> **Mars 版本**：`tileops0.1.0-hpcc3.10.2.6`——
> 本仓发布版本标识；其余版本线信息见 tags 与 [AGENTS.md](AGENTS.md)。

## 特性

**支持**：
- spec 驱动的算子定义/测试/基准形态（YAML spec + pytest + roofline 基准）；
- 运行栈：TileOPs → tilelang hpcc 后端（配对 tilelang-mars 源码构建）→ HPCC SDK 工具链（`htcc`）→ Mars GPU；
- 二元算术与归约（argreduce）算子套件真卡验证通过；
- 设备架构经 `hpccinfo` 自动探测；JIT 缓存可经 `TILELANG_CACHE_DIR` 隔离。

**不支持 / 已知限制**：
- 量化算子未专项验证/未基准（如实标注）；
- 运行栈强依赖 tilelang-mars 与配对 `apache-tvm-ffi`，版本错配会引发 JIT/ABI 问题；
- 调优（autotune）类 full 档用例依赖调优结果磁盘缓存，首跑/换构建行为见白名单机制（AGENTS.md）。

**分支与版本特性**：

| 分支 | 版本 | 特性要点 |
|---|---|---|
| `main` | 0.1.0 | 唯一版本线：二元算术/归约算子套件真卡验证通过 |

## 编译

前置条件：Python ≥ 3.12 venv + Mars 版 torch + tilelang-mars 源码构建 wheel + 配对 `apache-tvm-ffi`（离线 `--no-index` 安装）。

```bash
python3.12 -m venv ~/tileops-venv
# 离线安装运行依赖（torch / tilelang / 运行依赖 / pytest：--no-index --find-links <wheel 目录>）
pip install --no-deps --no-build-isolation -e .
```

完整构建环境、依赖与实机注意事项见 [AGENTS.md](AGENTS.md)。

## 验证

```bash
python -m pytest tests/ops/test_binary_arith.py tests/ops/test_argreduce.py -q
```

测试条件：Mars GPU 真卡；`LD_LIBRARY_PATH` 须含 SDK 的 MPI/运行库路径（见 AGENTS.md）；二元算术与归约套件全部通过、精度与参考实现一致（逐项实测数据见 [AGENTS.md](AGENTS.md)）。

## 运行

- 运行入口即算子测试套件（命令见「验证」节）；spec 定义的算子经 tilelang hpcc 后端 JIT 编译执行。
- 上游文档与 roofline 基准说明：见上游项目文档与 [AGENTS.md](AGENTS.md)。
- 算子性能：未开展专项基准（量化算子未基准，如实标注）。

## Release 情况

各版本以 tag 发布（源码发布，`pip install -e .` 直装，不附预编译 wheel）；见 [Releases](../../releases) 页。
许可与引用：见 [LICENSE](LICENSE)（MIT）；若对您的研究有帮助，请引用原始工作（引用信息见上游仓库）。

## Disclaimer / 免责声明

本仓库代码基于上游开源项目适配修改，仅供研究测试使用。运行产生的任何系统异常、GPU 硬件损坏、数据丢失等风险，均由使用者自行承担，仓库维护者不承担相关责任。使用即表示同意本声明。联系邮箱：labelnet@foxmail.com。

The code in this repository is adapted from upstream open-source projects for research and testing only. Users shall bear all risks including system exceptions, GPU hardware damage, data loss, etc. The maintainers are not liable for any damages. By using this code, you agree to this disclaimer. Contact: labelnet@foxmail.com.
