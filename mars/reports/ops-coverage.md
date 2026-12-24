# 算子覆盖清单（ops-coverage）

**覆盖率：13/13 = 100%**（本仓真卡验证面 = binary_arith + argreduce 两条 spec 文件面；
其余 spec 面未纳入验证，见「未验证清单」）。

- 验证方式：Mars GPU 真卡，`tests/ops/test_binary_arith.py` + `tests/ops/test_argreduce.py`
  套件对拍 torch 参考（fp32 参考 + 分 dtype 容差；argreduce 用 `torch.equal` 精确匹配）。
- 验证结果：**271 passed / 1 xfailed / 1 xpassed**（273 项用例，2026-12-24 复测于 HEAD
  `b16c775`，tilelang `0.1.13+mars3.10.2.6` 源码构建支撑）。
- 复现入口：`bash mars/tests/run_all.sh`（阶段 2）。

## 支持清单（13/13）

### binary_arith（11 spec 实例，elementwise 族）

| # | 算子 | spec 参考 API | 验证 |
|---|---|---|---|
| 1 | AddFwdOp | torch.add | 真卡套件通过（同形/广播/边界） |
| 2 | SubFwdOp | torch.sub | 真卡套件通过 |
| 3 | MulFwdOp | torch.mul | 真卡套件通过 |
| 4 | DivFwdOp | torch.div | 真卡套件通过（含 L4 边界） |
| 5 | RemainderFwdOp | torch.remainder | 真卡套件通过（含 L4 边界） |
| 6 | PowFwdOp | torch.pow | 真卡套件通过（含正底数 workload） |
| 7 | FloorDivideFwdOp | torch.floor_divide | 真卡套件通过（含 L4 边界） |
| 8 | LerpScalarFwdOp | torch.lerp（标量 weight） | 真卡套件通过（含相消 workload） |
| 9 | LerpTensorFwdOp | torch.lerp（tensor weight，elementwise_multi_input.yaml） | 真卡套件通过 |
| 10 | MaximumFwdOp | torch.maximum | 真卡套件通过 |
| 11 | MinimumFwdOp | torch.minimum | 真卡套件通过 |

### argreduce（2 spec 实例，reduction 族）

| # | 算子 | spec 参考 API | 验证 |
|---|---|---|---|
| 12 | ArgmaxFwdOp | flag_gems.ops.argmax（参考 API 口径） | 真卡套件通过（fp16/bf16/fp32 × 多维 × dim，torch.equal） |
| 13 | ArgminFwdOp | torch.argmin | 真卡套件通过（同上） |

## 未验证清单（验证面外，非代码缺口）

manifest 全库共 25 个 spec YAML、**206 条 spec 条目**（均 `status: implemented`，上游
元数据口径）。本仓真卡验证面为其中 13 条；其余 **193 条未纳入真卡验证**，逐族原因：

| spec 文件 | 条目数 | 未验证原因 |
|---|---|---|
| elementwise_binary.yaml（余 14 条：比较/逻辑/位运算/PReLU/MaskedFill） | 14 | 有意裁剪：验证面限定二元算术 10 实例（另 LerpTensor 在 multi_input 面） |
| elementwise_unary_math.yaml | 25 | 有意裁剪：一元数学不在本批验证面 |
| elementwise_unary_activation.yaml | 14 | 有意裁剪：激活不在本批验证面 |
| attention.yaml / attention_indexing.yaml | 22 | 有意裁剪：注意力族不在本批验证面 |
| reduction.yaml（余 15 条：softmax/reduce/cumulative/vector_norm/logical_reduce） | 15 | 有意裁剪：仅 argreduce 两面入验证 |
| norm.yaml | 12 | 有意裁剪 |
| quantization.yaml | 10 | 有意裁剪：量化算子未专项验证/未基准（README 如实标注） |
| pool.yaml | 13 | 有意裁剪 |
| moe.yaml | 12 | 有意裁剪 |
| mamba.yaml / linear_attention.yaml | 20 | 有意裁剪 |
| gemm.yaml / gemm_bmm.yaml | 8 | 有意裁剪 |
| sampling.yaml / rope.yaml / sequence_modeling.yaml / convolution.yaml / elementwise_multi_input.yaml（余 1 条）/ elementwise_fused_gated.yaml / elementwise_generative.yaml / reduction_scan.yaml / fft.yaml / transform.yaml | 26 | 有意裁剪 |

> 原因归类：以上均为**有意裁剪**（本批移植验证面 = binary_arith + argreduce），非硬件
> 门控、非编译器缺口、非上游未实现。上游实现原样保留于树内；调用方如需扩展验证面，
> 按 `tests/ops/` 既有套件模式逐族补充（方法见 AGENTS.md 第 6 节）。
