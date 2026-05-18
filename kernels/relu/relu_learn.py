import os
import shutil
import subprocess
import time
from typing import Any, Callable, Optional

import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)

_ROOT = os.path.dirname(os.path.abspath(__file__))
_CU = os.path.join(_ROOT, "relu_learn.cu")

if not torch.cuda.is_available():
    raise RuntimeError(
        "需要 CUDA：请在 salloc 申请到 GPU 的计算节点上运行，并确认已激活带 CUDA 的 PyTorch（conda activate leetcuda）。"
    )


def _prepare_cuda_extension_build_env() -> None:
    """在部分集群节点上规避常见问题：默认 GCC 过旧、PyTorch 对 sm_90a 等架构字符串解析失败。"""
    if "TORCH_CUDA_ARCH_LIST" not in os.environ:
        try:
            major, minor = torch.cuda.get_device_capability()
            os.environ["TORCH_CUDA_ARCH_LIST"] = f"{major}.{minor}"
        except Exception:
            pass
    if os.environ.get("CXX") or os.environ.get("CC"):
        return
    gcc = shutil.which("gcc")
    if not gcc:
        return
    try:
        out = subprocess.run(
            [gcc, "-dumpfullversion", "-dumpversion"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        main = int(out.stdout.strip().split(".")[0])
    except (ValueError, IndexError, subprocess.TimeoutExpired, OSError):
        return
    if main < 9 and shutil.which("clang++"):
        os.environ.setdefault("CXX", "clang++")
        os.environ.setdefault("CC", "clang")


_prepare_cuda_extension_build_env()

# Load the CUDA kernel as a python module（sources 相对 __file__，避免从仓库根目录执行时找不到 .cu）
lib = load(
    name="relu_learn_lib",
    sources=[_CU],
    extra_cuda_cflags=[
        "-O3",
        "-U__CUDA_NO_HALF_OPERATORS__",
        "-U__CUDA_NO_HALF_CONVERSIONS__",
        "-U__CUDA_NO_HALF2_OPERATORS__",
        "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
        "--expt-relaxed-constexpr",
        "--expt-extended-lambda",
        "--use_fast_math",
    ],
    extra_cflags=["-std=c++17"],
)


def run_benchmark(
    perf_func: Callable[..., Any],
    x: torch.Tensor,
    tag: str,
    out: Optional[torch.Tensor] = None,
    warmup: int = 10,
    iters: int = 1000,
    show_all: bool = False,
):
    if out is not None:
        out.fill_(0)
    # warmup
    if out is not None:
        for i in range(warmup):
            perf_func(x, out)
    else:
        for i in range(warmup):
            _ = perf_func(x)
    torch.cuda.synchronize()

    start = time.time()
    # iters
    if out is not None:
        for i in range(iters):
            perf_func(x, out)
    else:
        for i in range(iters):
            out = perf_func(x)
    torch.cuda.synchronize()
    end = time.time()
    total_time = (end - start) * 1000  # ms
    mean_time = total_time / iters
    out_info = f"out_{tag}"
    out_val = out.flatten().detach().cpu().numpy().tolist()[:2]
    out_val = [round(v, 8) for v in out_val]
    out_val = [f"{v:<12}" for v in out_val]
    print(f"{out_info:>18}: {out_val}, time:{mean_time:.8f}ms")
    if show_all:
        print(out)
    return out, mean_time


Ss = [1024, 2048, 4096]
Ks = [1024, 2048, 4096]
SKs = [(S, K) for S in Ss for K in Ks]

for S, K in SKs:
    print("-" * 85)
    print(" " * 40 + f"S={S}, K={K}")
    x = torch.randn((S, K)).cuda().float().contiguous()
    y = torch.zeros_like(x).cuda().float().contiguous()
    run_benchmark(lib.relu_f32, x, "f32", y)
    run_benchmark(lib.relu_f32x4, x, "f32x4", y)
    run_benchmark(torch.relu, x, "f32_th")

    print("-" * 85)
    x_f16 = x.half().contiguous()
    y_f16 = y.half().contiguous()
    run_benchmark(lib.relu_f16, x_f16, "f16", y_f16)
    run_benchmark(lib.relu_f16x2, x_f16, "f16x2", y_f16)
    run_benchmark(lib.relu_f16x8, x_f16, "f16x8", y_f16)
    run_benchmark(lib.relu_f16x8_pack, x_f16, "f16x8pack", y_f16)
    run_benchmark(torch.relu, x_f16, "f16_th")
    print("-" * 85)
