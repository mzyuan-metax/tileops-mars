# 函数 API 覆盖清单（api-coverage）

**覆盖率：42/42 = 100%**（公共 API 名称可解析 + 契约验证；执行入口经真卡套件验证）。

- 验证方式（三层）：
  1. **名称解析实测**：42 个公共名称逐一 `getattr` 解析（2026-12-24，真机 venv）——
     **42/42 通过**；
  2. **契约测试**：`tests/test_public_api.py` + `tests/test_check_api_compat.py` +
     `tests/test_backend.py`（CPU，无 GPU/tilelang 依赖面）——**111 passed**（62 + 49）；
  3. **执行入口真卡验证**：`Op.__call__` 前向执行与后端派发经算子套件端到端验证
     （271 passed，见 ops-coverage.md）。
- 复现入口：`bash mars/tests/run_all.sh`（阶段 3）。

## 支持清单（42/42，按功能面分组）

### A. 包入口与惰性加载（tileops 顶层，26 项）

| 项 | 说明 | 验证 |
|---|---|---|
| 15 个算子族惰性模块（elementwise/reduction/norm/quantization/gemm/pool/convolution/transform/moe/sampling/rope/attention/linear_attention/mamba/sequence_modeling） | PEP 562 惰性解析；import tileops 不拉入 torch | 名称解析 + test_public_api（族-树一致性/单家族归属/裸导入解析） |
| `Op` | 算子基类（执行入口基类） | 名称解析 + 真卡套件端到端 |
| `__version__` | 发行版元数据版本 | 名称解析（实测 `0.1.0+mars3.10.2.6`） |
| backend 顶层透传 9 项：`BUILTIN`、`AmbiguousTargetError`、`BackendError`、`OpNotAvailableError`、`UnknownTargetError`、`default_target`、`load_failures`、`registered_targets`、`set_default_target` | 与 tileops.backend 同一对象 | 名称解析 + test_backend 契约 |

### B. 后端目标注册与派发（tileops.backend，扩展 9 项 + 上述 10 项）

| 项 | 说明 | 验证 |
|---|---|---|
| `register_detector` / `register_kernel_builder` / `register_device_facts` | 后端注册 API（spec 注册面：检测器/内核构造器/设备事实） | test_backend 契约（注册行为经可观察面断言） |
| `Target` / `TensorSpec` / `DeviceFacts` / `KernelResult` / `BuildKernel` / `ReadDeviceFacts` | 协议类型（值类型） | 名称解析 + test_backend |
| `default_target` / `set_default_target` / `registered_targets` / `load_failures` | 目标查询/切换/失败台账 | 名称解析 + test_backend；本环境 `registered_targets()==[]`（内置算子走 build-target 路径，注册表为空属设计行为，非缺口） |

### C. Spec manifest 加载（tileops.manifest，7 项）

| 项 | 说明 | 验证 |
|---|---|---|
| `load_manifest` / `load_workloads` / `load_adts` / `manifest_files` | YAML spec 装载（206 条 spec 条目的读取面） | 名称解析 + 真卡套件 workload 实例化端到端 |
| `entry_plan` / `instantiate` / `Call` | workload 计划/实例化/调用值类型 | 名称解析 + 真卡套件端到端 |

### D. 算子执行入口（跨族）

| 项 | 说明 | 验证 |
|---|---|---|
| `Op.__call__`（前向执行） | 13 个已验证算子的执行入口 | 真卡套件 273 项用例端到端（vs torch 参考对拍） |

## 不支持清单

**无**——公共 API 面无缺失项（`__all__` 全集 42 名称全部可解析且契约验证）。

边界说明（非 API 缺口）：
- 本项目为库形态，**无 CLI / 服务 / Web 界面**（不建对应覆盖清单）；
- roofline 基准（`benchmarks/`）为可选面，不计入函数 API 覆盖率；
- 后端注册表 API 完整暴露，但本环境无第三方内核构造器注册（内置算子编译经
  tilelang hpcc 后端 build-target 路径，已真卡验证）。
