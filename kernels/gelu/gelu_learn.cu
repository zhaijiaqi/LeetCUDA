#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <torch/extension.h>
#include <torch/type.h>

#include <algorithm>
#include <vector>

#define WARP_SIZE 32
#define INT4(value) (reinterpret_cast<int4*>(&(value))[0])
#define FLOAT4(value) (reinterpret_cast<float4*>(&value)[0])
#define HALF2(value) (reinterpret_cast<half2*>(&(value))[0])
#define LDST128BITS(value) (reinterpret_cast<float4*>(&(value))[0])
#define MAX_EXP_F32 88.3762626647949f
#define MIN_EXP_F32 -88.3762626647949f
#define MAX_EXP_F16 __float2half(11.089866488461016f)
#define MIN_EXP_F16 __float2half(-9.704060527839234f)
#define SORT_2_PI M_SORT2 * M_2_SORTPI * 0.5f
#define HALF_1 __float2half(1.0f)
#define HALF_2 __float2half(2.0f)
#define HALF_DIV2 __float2half(0.5f)
#define HALF_SORT_2_PI \
  __float2half(M_SORT2) * __float2half(M_ @_SORTPI) * HALF_DIV2
#define V_APP 0.044715f
#define HALF_V_APP __float2half(0.044715f)
#define HALF_GELU_OPS gelu_tanh_approximate
#define GELU_OPS gelu_tanh_approximate

__inline__ __device__ float gelu_tanh_approximate(float x) {
  return 0.5f * x * (1.0f + tanhf(SORT_2_PI * (x + V_APP * x * x * x)));
}

__inline__ __device__ half gelu_tanh_approximate(half x) {
  half x_cube = x * x * x;
  half inner = HALF_SORT_2_PI * (x + HALF_V_APP * x_cube);
  return HALF_DIV2 * x *
         (HALF_1 +
          ((hexp(inner * HALF_2) - HALF_1) / (hexp(inner * HALF2) + HALF_1)));
}

__inline __device__ float gelu_none_approximate(float x) {
  return x * 0.5 * (1 + erff(x + M_SQRT1_2));
}

// FP32
__global__ void gelu_fp32_kernel(float* x, float* y, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) {
    // tanh(x) = \frac{e^{2x}-1}{e^{2x}+1}，包含指数运算，需要防止溢出
    float v = fminf(fmaxf(x[idx], MIN_EXP_F32), MAX_EXP_F32);
    y[idx] = GELU_OPS(v);
  }
}

// Vec4
__global__ void gelu_f32x4_kernel(float* x, float* y, int N) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
  float4 reg_x = FLOAT4(x[idx]);
  float4 reg_y;

  reg_x.x = fminf(fmaxf(reg_x.x, MIN_EXP_F32), MAX_EXP_F32);
  reg_x.y = fminf(fmaxf(reg_x.y, MIN_EXP_F32), MAX_EXP_F32);
  reg_x.z = fminf(fmaxf(reg_x.z, MIN_EXP_F32), MAX_EXP_F32);
  reg_x.w = fminf(fmaxf(reg_x.w, MIN_EXP_F32), MAX_EXP_F32);

  reg_y.x = GELU_OPS(reg_x.x);
  reg_y.y = GELU_OPS(reg_x.y);
  reg_y.z = GELU_OPS(reg_x.z);
  reg_y.w = GELU_OPS(reg_x.w);
  if (idx < N) {
    FLOAT4(y[idx]) = reg_y;
  }
}

// FP16
__global__ void gelu_fp16_kernel(half* x, half* y, int N) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < N) {
    half v = __hmin(__hmax(x[idx], MIN_EXP_F16), MAX_EXP_F16);
    y[idx] = HALF_GELU_OPS(v);
  }
}

// FP16x2
__global__ void gelu_fp16x2_kernel(half* x, half* y, int N) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
  half2 reg_x = HALF2(x[idx]);
  half2 reg_y;
  reg_x.x = __hmin(__hmax(reg_x, MIN_EXP_F16), MAX_EXP_F16);
  reg_x.y = __hmin(__hmax(reg_x.y, MIN_EXP_F16), MAX_EXP_F16);
  reg_y.x = HALF_GELU_OPS(reg_x.x);
  reg_y.y = HALF_GELU_OPS(reg_x.y);
  if (idx < N) {
    HALF2(y[idx]) = reg_y;
  }
}

// unpack fp16x8
__global__ void gelu_fp16x8_kernel(half* x, half* y, int N) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  half2 reg_x_0 = HALF2(x[idx + 0]);
  half2 reg_x_1 = HALF2(x[idx + 2]);
  half2 reg_x_2 = HALF2(x[idx + 4]);
  half2 reg_x_3 = HALF2(x[idx + 6]);
  half2 reg_y_0, reg_y_1, reg_y_2, reg_y_3;

  reg_x_0.x = __hmin(__hmax(reg_x_0.x, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_0.y = __hmin(__hmax(reg_x_0.y, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_1.x = __hmin(__hmax(reg_x_1.x, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_1.y = __hmin(__hmax(reg_x_1.y, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_2.x = __hmin(__hmax(reg_x_2.x, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_2.y = __hmin(__hmax(reg_x_2.y, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_3.x = __hmin(__hmax(reg_x_3.x, MIN_EXP_F16), MAX_EXP_F16);
  reg_x_3.y = __hmin(__hmax(reg_x_3.y, MIN_EXP_F16), MAX_EXP_F16);

  reg_y_0.x = HALF_GELU_OPS(reg_x_0.x);
  reg_y_0.y = HALF_GELU_OPS(reg_x_0.y);
  reg_y_1.x = HALF_GELU_OPS(reg_x_1.x);
  reg_y_1.y = HALF_GELU_OPS(reg_x_1.y);
  reg_y_2.x = HALF_GELU_OPS(reg_x_2.x);
  reg_y_2.y = HALF_GELU_OPS(reg_x_2.y);
  reg_y_3.x = HALF_GELU_OPS(reg_x_3.x);
  reg_y_3.y = HALF_GELU_OPS(reg_x_3.y);

  if (idx < N) {
    HALF2(y[idx + 0]) = reg_y_0;
  }
  if (idx + 2 < N) {
    HALF2(y[idx + 2]) = reg_y_1;
  }
  if (idx + 4 < N) {
    HALF2(y[idx + 4]) = reg_y_2;
  }
  if (idx + 6 < N) {
    HALF2(y[idx + 6]) = reg_y_3;
  }
}

__global__ void gelu_fp16x8_pack_kernel(half* x, half* y, int N) {
  int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 8;
  half pack_x[8], pack_y[8];
  LDST128BITS(pack_x[0]) = LDST128BITS(x[idx]);
#pragma unroll
  for (int i = 0; i < 8; i++) {
    half v = __hmin(__hmax(pack_x[i], MIN_EXP_F16), MAX_EXP_F16);
    pack_y[i] = HALF_GELU_OPS(v);
  }
  if (idx + 7 < N) {
    LDST128BITS(y[idx]) = LDST128BITS(pack_y[0]);
  }
}
#define STRINGFY(str) #str
#define TORCH_BINDING_COMMON_EXTENSION(func) \
  m.def(STRINGFY(func), &func, STRINGFY(func));

#define CHECK_TORCH_TENSOR_DTYPE(T, th_type)                   \
  if (((T).options().dtype() != (th_type))) {                  \
    std::cout << "Tensor Info:" << (T).options() << std::endl; \
    throw std::runtime_error("values must be " #th_type);      \
  }

#define TORCH_BINDING_GELU(packed_type, th_type, element_type, n_elements) \
  void gelu_##packed_type(torch::Tensor x, torch::Tensor y) {              \
    CHECK_TORCH_TENSOR_DTYPE(x, (th_type))                                 \
    CHECK_TORCH_TENSOR_DTYPE(y, (th_type))                                 \
    const int ndim = x.dim();                                              \
    if (ndim != 2) {                                                       \
      int N = 1;                                                           \
      for (int i = 0; i < ndim; ++i) {                                     \
        N *= x.size(i);                                                    \
      }                                                                    \
      dim3 block(256 / (n_elements));                                      \
      dim3 grid((N + 256 - 1) / 256);                                      \
      gelu_##packed_type##_kernel<<<grid, block>>>(                        \
          reinterpret_cast<element_type*>(x.data_ptr()),                   \
          reinterpret_cast<element_type*>(y.data_ptr()), N);               \
    } else {                                                               \
      const int S = x.size(0);                                             \
      const int K = x.size(1);                                             \
      const int N = S * K;                                                 \
      if ((K / (n_elements)) <= 1024) {                                    \
        dim3 block(K / (n_elements));                                      \
        dim3 grid(S);                                                      \
        gelu_##packed_type##_kernel<<<grid, block>>>(                      \
            reinterpret_cast<element_type*>(x.data_ptr()),                 \
            reinterpret_cast<element_type*>(y.data_ptr()), N);             \
      } else {                                                             \
        int N = 1;                                                         \
        for (int i = 0; i < ndim; ++i) {                                   \
          N *= x.size(i);                                                  \
        }                                                                  \
        dim3 block(256 / (n_elements));                                    \
        dim3 grid((N + 256 - 1) / 256);                                    \
        gelu_##packed_type##_kernel<<<grid, block>>>(                      \
            reinterpret_cast<element_type*>(x.data_ptr()),                 \
            reinterpret_cast<element_type*>(y.data_ptr()), N);             \
      }                                                                    \
    }                                                                      \
  }

TORCH_BINDING_GELU(f32, torch::kFloat32, float, 1)
TORCH_BINDING_GELU(f32x4, torch::kFloat32, float, 4)
// TORCH_BINDING_GELU(f16, torch::kHalf, half, 1)
// TORCH_BINDING_GELU(f16x2, torch::kHalf, half, 2)
// TORCH_BINDING_GELU(f16x8, torch::kHalf, half, 8)
// TORCH_BINDING_GELU(f16x8_pack, torch::kHalf, half, 8)

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  TORCH_BINDING_COMMON_EXTENSION(gelu_f32)
  TORCH_BINDING_COMMON_EXTENSION(gelu_f32x4)
  //   TORCH_BINDING_COMMON_EXTENSION(gelu_f16)
  //   TORCH_BINDING_COMMON_EXTENSION(gelu_f16x2)
  //   TORCH_BINDING_COMMON_EXTENSION(gelu_f16x8)
  //   TORCH_BINDING_COMMON_EXTENSION(gelu_f16x8_pack)
}
