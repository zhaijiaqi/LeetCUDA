#include <iostream>
#include <cuda_runtime.h>
#include <time.h>

#define OFFSET(row, col, ld) ((row) * (ld) + (col))
#define FLOAT4(value) (reinterpret_cast<float4 *>(&value)[0])

struct Matrix {
    int height;
    int width;
    float *elem;
};

__device__ float getElem(Matrix *M, int row, int col) {
    return M->elem[row * M->width + col];
}

__device__ void setElem(Matrix *M, int row, int col, float value) {
    M->elem[row * M->width + col] = value;
}

__global__ void matMulKernel(Matrix *A, Matrix *B, Matrix *C) {
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    float Cvalue = 0.0;
    for (int i = 0; i < A->width; i++) {
        Cvalue += getElem(A, row, i) * getElem(B, i, col);
    }
    setElem(C, row, col, Cvalue);
}

__global__ void sgemm_V1(Matrix *A, Matrix *B, Matrix *C, const int M, const int N, const int K) {
    const int BM = 128;
    const int BN = 128;
    const int BK = 8;
    const int TM = 8;
    const int TN = 8;
    const int bx = blockIdx.x;
    const int by = blockIdx.y;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * blockDim.x + tx;

    // SMEM 上分别为 A和B 开辟 (BM, BK), (BK, BN) 的空间
    __shared__ float s_a[BM][BK];
    __shared__ float s_b[BK][BN];

    // 初始化当前 thread 所维护的 C 矩阵（确定长度的数组，应该定义在寄存器上）
    float r_c[TM][TN] = {0.0};
    /*  当前 thread 负责把A中相关数据从 global memory 加载到 SMEM
        SMEM上的A是128x8的矩阵
        需要加载：128行 × 8列 = 1024个float
        每个线程用FLOAT4一次加载4个float，共需要 1024/4 = 256次加载，正好等于线程数256
        映射逻辑：
            tid=0:  加载 s_a[0][0-3]  (smem_m=0, smem_k=0)
            tid=1:  加载 s_a[0][4-7]  (smem_m=0, smem_k=4)
            tid=2:  加载 s_a[1][0-3]  (smem_m=1, smem_k=0)
            tid=3:  加载 s_a[1][4-7]  (smem_m=1, smem_k=4)
            ...
            tid=254: 加载 s_a[127][0-3] (smem_m=127, smem_k=0)
            tid=255: 加载 s_a[127][4-7] (smem_m=127, smem_k=4)
    */
    int load_a_smem_m = tid >> 1;       // 该thread负责加载的第一个数在s_a中的row
    int load_a_smem_k = (tid & 1) << 2; // 该thread负责加载的第一个数在s_a中的col
    /*  当前 thread 负责把B中相关数据从 global memory 加载到 SMEM
        SMEM上的B是8x128的矩阵
        需要加载：8行 × 128列 = 1024个float
        同样需要256次FLOAT4加载
        映射逻辑：
            tid=0:   加载 s_b[0][0-3]   (smem_k=0, smem_n=0)
            tid=1:   加载 s_b[0][4-7]   (smem_k=0, smem_n=4)
            ...
            tid=31:  加载 s_b[0][124-127] (smem_k=0, smem_n=124)
            tid=32:  加载 s_b[1][0-3]   (smem_k=1, smem_n=0)
            ...
            tid=255: 加载 s_b[7][124-127] (smem_k=7, smem_n=124)
    */
    int load_b_smem_k = tid >> 5;        // 该thread负责加载的第一个数在s_b中的row
    int load_b_smem_n = (tid & 31) << 2; // 该thread负责加载的第一个数在s_b中的col

    // global memory 地址计算
    int load_a_gmem_m = by * BM + load_a_smem_m; // global row of a
    int load_b_gmem_n = bx * BN + load_b_smem_n; // global col of b

    /*  把 A,B 从 gmem 加载到 smem 上
        对每个block，它都要经历K/Bk = 128/8 = 16次循环，每次循环计算一块s_a * s_b的结果
        这也意味着，对每个block内的每个thread，它的外循环也是16次
    */
    for (int bk = 0; bk < (K + BK - 1) / BK; bk++) {
        int load_a_gmem_k = bk * BK + load_a_smem_k;
        int load_a_gmem_addr = OFFSET(load_a_gmem_m, load_a_gmem_k, A->width);
        FLOAT4(s_a[load_a_smem_m][load_a_smem_k]) = FLOAT4(A->elem[load_a_gmem_addr]);
        int load_b_gmem_k = bk * BK + load_b_smem_k;
        int load_b_gmem_addr = OFFSET(load_b_gmem_k, load_b_gmem_n, N);
        FLOAT4(s_b[load_b_smem_k][load_b_smem_n]) = FLOAT4(B->elem[load_b_gmem_addr]);
        // 所有 thread 间做一次同步，保证在下面计算时，s_a 和 s_b 相关的数据已经从 gmem 加载到 smem 上了
        __syncthreads();

        // 逐步累加计算当前 thread 所维护的 (TM, TN) 结果
#pragma unroll
        for (int k = 0; k < BK; k++) {
#pragma unroll
            for (int m = 0; m < TM; m++) {
#pragma unroll
                for (int n = 0; n < TN; n++) {
                    int comp_a_smem_m = ty * TM + m;
                    int comp_b_smem_n = tx * TN + n;
                    // 从 SMEM 上各加载一个元素到 reg 再计算
                    r_c[m][n] += s_a[comp_a_smem_m][k] * s_b[k][comp_b_smem_n];
                }
            }
        }
        // 做一次同步，确保所有 thread 都计算完当前所维护的 (TM, TN) 块
        __syncthreads();
    }

    // 写回结果
#pragma unroll
    for (int i = 0; i < TM; i++) {
        int store_c_gmem_m = by * BM + ty * TM + i;
#pragma unroll
        for (int j = 0; j < TN; j += 4) {
            int store_c_gmem_n = bx * BN + tx * TN + j;
            int store_c_gmem_addr = OFFSET(store_c_gmem_m, store_c_gmem_n, N);
            FLOAT4(C->elem[store_c_gmem_addr]) = FLOAT4(r_c[i][j]);
        }
    }
}

int main() {
    int width = 1 << 10;
    int height = 1 << 10;
    Matrix *A, *B, *C;
    // 申请托管内存
    cudaMallocManaged((void **)&A, sizeof(Matrix));
    cudaMallocManaged((void **)&B, sizeof(Matrix));
    cudaMallocManaged((void **)&C, sizeof(Matrix));
    int nBytes = width * height * sizeof(float);
    cudaMallocManaged((void **)&A->elem, nBytes);
    cudaMallocManaged((void **)&B->elem, nBytes);
    cudaMallocManaged((void **)&C->elem, nBytes);
    // 初始化数据
    A->height = height;
    A->width = width;
    B->height = height;
    B->width = width;
    C->height = height;
    C->width = width;
    for (int i = 0; i < height * width; i++) {
        A->elem[i] = 1.0;
        B->elem[i] = 2.0;
    }
    dim3 blockSize(32, 32);
    dim3 gridSize((width + blockSize.x - 1) / blockSize.x, (height + blockSize.y - 1) / blockSize.y);
    cudaEvent_t start, stop;
    cudaEventCreate(&start);
    cudaEventCreate(&stop);
    cudaEventRecord(start,0);
    matMulKernel<<<gridSize, blockSize>>>(A, B, C);
    cudaEventRecord(stop,0);
    cudaEventSynchronize(stop);
    float milliseconds = 0;
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("kernel execution time: %f ms\n", milliseconds);
    float maxError = 0.0;
    for (int i = 0; i < width; ++i) {
        maxError = fmax(maxError, fabs(C->elem[i] - 2 * width));
    }
    std::cout << "最大误差：" << maxError << std::endl;

    for(int i=0;i<height*width;i++){
        C->elem[i] = 0.0;
    }
    // sgemm_V1 需要 16x16 的线程块 (256 threads)，以及相应的 grid 大小
    // BM=128, BN=128, TM=8, TN=8, 所以线程块大小为 (BN/TN, BM/TM) = (16, 16)
    dim3 blockSize_sgemm(16, 16);
    dim3 gridSize_sgemm((width + 128 - 1) / 128, (height + 128 - 1) / 128);
    cudaEventRecord(start,0);
    sgemm_V1<<<gridSize_sgemm, blockSize_sgemm>>>(A, B, C, A->height, B->width, A->width);
    cudaEventRecord(stop, 0);
    cudaEventSynchronize(stop);
    cudaEventElapsedTime(&milliseconds, start, stop);
    printf("sgemm_V1 execution time: %f ms\n", milliseconds);
    maxError = 0.0;
    for (int i = 0; i < width; ++i) {
        maxError = fmax(maxError, fabs(C->elem[i] - 2 * width));
    }
    std::cout << "最大误差：" << maxError << std::endl;

    cudaEventDestroy(start);
    cudaEventDestroy(stop);
    cudaDeviceSynchronize();

    return 0;
}