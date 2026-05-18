import math
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import torch
from torch.utils.cpp_extension import load

torch.set_grad_enabled(False)


# 用法：
#   cd /home/bingxing2/home/scx7axu/program/LeetCUDA/kernels/elementwise
#   python elementwise_learn.py
#
# 说明：会编译并加载 elementwise_learn.cu，然后做正确性对齐与性能测试。


lib = load(
    name="elementwise_learn_lib",
    sources=["elementwise_learn.cu"],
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
    extra_cflags=["-O3", "-std=c++17"],
)


@dataclass
class BenchResult:
    ms: float
    gbps: float
    cpt_gbps: float


def _bytes_moved(numel: int, element_size: int) -> int:
    # 读 a,b 写 c
    return numel * 3 * element_size


def _bench_inplace(
    fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None],
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    warmup: int = 20,
    iters: int = 2000,
) -> BenchResult:
    for _ in range(warmup):
        fn(a, b, c)
    torch.cuda.synchronize()

    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn(a, b, c)
    end.record()
    torch.cuda.synchronize()

    total_ms = start.elapsed_time(end)
    mean_ms = total_ms / iters
    gbps = _bytes_moved(a.numel(), a.element_size()) / (mean_ms * 1e-3) / 1e9
    cpt_gbps = a.numel() / (mean_ms * 1e-3) / 1e9
    return BenchResult(ms=mean_ms, gbps=gbps, cpt_gbps=cpt_gbps)


def _max_abs_err(x: torch.Tensor, y: torch.Tensor) -> float:
    return (x.float() - y.float()).abs().max().item()


def check_correctness(S: int, K: int, seed: int = 0) -> Dict[str, float]:
    torch.manual_seed(seed)
    a = torch.randn((S, K), device="cuda", dtype=torch.float32).contiguous()
    b = torch.randn((S, K), device="cuda", dtype=torch.float32).contiguous()

    # FP32
    ref = (a + b).contiguous()
    out = torch.empty_like(a)
    lib.elementwise_add_f32(a, b, out)
    err_f32 = _max_abs_err(out, ref)

    out.zero_()
    lib.elementwise_add_f32x4(a, b, out)
    err_f32x4 = _max_abs_err(out, ref)

    # FP16（用 FP16 reference，对齐加法语义；误差用 fp32 计算）
    a16 = a.half().contiguous()
    b16 = b.half().contiguous()
    ref16 = (a16 + b16).contiguous()
    out16 = torch.empty_like(a16)
    lib.elementwise_add_f16(a16, b16, out16)
    err_f16 = _max_abs_err(out16, ref16)

    out16.zero_()
    lib.elementwise_add_f16x2(a16, b16, out16)
    err_f16x2 = _max_abs_err(out16, ref16)
    
    out.zero_()
    lib.elementwise_add_f16x8(a16, b16, out16)
    err_f16x8 = _max_abs_err(out16, ref16)
    
    out.zero_()
    lib.elementwise_add_f16x8_pack(a16, b16, out16)
    err_f16x8_pack = _max_abs_err(out16, ref16)

    return {
        "f32_max_abs_err": err_f32,
        "f32x4_max_abs_err": err_f32x4,
        "f16_max_abs_err": err_f16,
        "f16x2_max_abs_err": err_f16x2,
        "f16x8_max_abs_err": err_f16x8,
        'f16x8_pack_max_abs_err': err_f16x8_pack,
    }


def benchmark(S: int, K: int) -> Dict[str, BenchResult]:
    a = torch.randn((S, K), device="cuda", dtype=torch.float32).contiguous()
    b = torch.randn((S, K), device="cuda", dtype=torch.float32).contiguous()
    c = torch.empty_like(a)

    r_f32 = _bench_inplace(lib.elementwise_add_f32, a, b, c)
    r_f32x4 = _bench_inplace(lib.elementwise_add_f32x4, a, b, c)

    a16 = a.half().contiguous()
    b16 = b.half().contiguous()
    c16 = torch.empty_like(a16)
    r_f16 = _bench_inplace(lib.elementwise_add_f16, a16, b16, c16)
    r_f16x2 = _bench_inplace(lib.elementwise_add_f16x2, a16, b16, c16)
    r_f16x8 = _bench_inplace(lib.elementwise_add_f16x8, a16, b16, c16)
    r_f16x8_pack = _bench_inplace(lib.elementwise_add_f16x8_pack, a16, b16, c16)

    return {
        "f32": r_f32,
        "f32x4": r_f32x4,
        "f16": r_f16,
        "f16x2": r_f16x2,
        "f16x8": r_f16x8,
        "f16x8_pack": r_f16x8_pack
    }


def _fmt(r: BenchResult) -> str:
    return f"{r.ms:.6f} ms, bandwidth: {r.gbps:.2f} GB/s, {r.cpt_gbps:.2f} Gflops"


if __name__ == "__main__":
    shapes = [(1024, 1024), (2048, 2048), (4096, 4096)]
    for (S, K) in shapes:
        print("-" * 90)
        print(f"S={S}, K={K}, N={S*K:,}")

        errs = check_correctness(S, K, seed=0)
        for k, v in errs.items():
            print(f"{k:>18}: {v:.6e}")

        results = benchmark(S, K)
        for name, r in results.items():
            print(f"{name:>18}: {_fmt(r)}")


