"""编译链健康冒烟：tilelang hpcc 后端 → htcc → Mars GPU。

运行条件（条件注释；一键运行入口 = 同目录 run_all.sh）：
- 真机：Mars GPU（hpcc 栈），HPCC SDK 位于 HPCC_PATH（默认 /opt/hpcc）；
- venv：已按 mars/requirements.txt 安装（torch / tilelang / pytest）；
- **HPCC_PATH 必须先于 import torch 生效**——Mars 版 torch 以该变量门控 USE_HPCC，
  本模块在 import torch 之前 setdefault，run_all.sh 亦在 shell 层先行 export；
- CUDA_VISIBLE_DEVICES 指向空闲卡；运行前 ht-smi 确认。

验证内容：
1. torch 识别 Mars GPU（cuda.is_available）；
2. tilelang hpcc 后端编译最小 elementwise kernel（经 htcc 出设备代码）；
3. 真卡运行结果与 torch 参考逐位/近逐位一致。
"""

import os

# 必须先于 import torch：Mars 版 torch 在 import 时读取 HPCC_PATH 决定 USE_HPCC。
os.environ.setdefault("HPCC_PATH", "/opt/hpcc")

import pytest

torch = pytest.importorskip("torch", reason="torch (mars build) required")

if not torch.cuda.is_available():
    pytest.skip("no Mars GPU visible (CUDA_VISIBLE_DEVICES / driver)", allow_module_level=True)

tilelang = pytest.importorskip("tilelang", reason="tilelang (mars build) required")


def test_compile_chain_add_kernel():
    """tilelang hpcc 后端编译加法 kernel 并真卡运行，对拍 torch 参考。"""
    import tilelang.language as T

    @tilelang.jit(out_idx=[-1])
    def add_kernel(M, N, block_M=128):
        @T.prim_func
        def main(
            A: T.Tensor((M, N), "float32"),
            B: T.Tensor((M, N), "float32"),
            C: T.Tensor((M, N), "float32"),
        ):
            with T.Kernel(T.ceildiv(N, block_M), T.ceildiv(M, 1), threads=128) as (bx, by):
                for i, j in T.Parallel(1, block_M):
                    C[by, bx * block_M + j] = A[by, bx * block_M + j] + B[by, bx * block_M + j]

        return main

    kernel = add_kernel(256, 1024)
    a = torch.randn(256, 1024, device="cuda")
    b = torch.randn(256, 1024, device="cuda")
    c = kernel(a, b)
    ref = a + b
    assert torch.allclose(c, ref, rtol=1e-5, atol=1e-6), (
        f"max_abs_err={(c - ref).abs().max().item()}"
    )


def test_device_arch_detection():
    """hpccinfo 设备架构探测可用（tilelang hpcc 后端编译前置）。"""
    import shutil
    import subprocess

    hpcc_path = os.environ["HPCC_PATH"]
    hpccinfo = shutil.which("hpccinfo") or os.path.join(hpcc_path, "bin", "hpccinfo")
    if not os.path.exists(hpccinfo):
        pytest.skip(f"hpccinfo not found at {hpccinfo}")
    out = subprocess.run(
        [hpccinfo], capture_output=True, text=True, timeout=60, check=False
    ).stdout
    assert "Name:" in out, f"hpccinfo output lacks Name: field:\n{out}"
