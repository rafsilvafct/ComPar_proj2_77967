// LayerNorm forward: per-row (rows = B*T) over C channels, affine
// weight/bias.


#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

#define MAX_WARPS_PER_LINE 4

__global__ static void layernorm_forward_kernel(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const float* x = inp + row * C;
        float* y = out + row * C;
        float mean = 0.0f;
        for (int c = 0; c < C; c++) mean += x[c];
        mean /= static_cast<float>(C);
        float var = 0.0f;
        for (int c = 0; c < C; c++) {
            float d = x[c] - mean;
            var += d * d;
        }
        var /= static_cast<float>(C);
        float rstd = 1.0f / std::sqrt(var + eps);
        for (int c = 0; c < C; c++) {
            y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

__device__ float blockSum(float value, float* mem_share_by_warps) {
    int num_thread_in_warp = threadIdx.x % warpSize;
    int num_warp  = threadIdx.x / warpSize;

    for(int delta = warpSize/2; delta > 0; delta = delta/2) {
        value += __shfl_down_sync(0xffffffff, value, delta);
    }

    if(num_thread_in_warp == 0) {
        mem_share_by_warps[num_warp] = value;
    }
    __syncthreads();

    float sum = 0.0f;
    if(threadIdx.x == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 0; i < num_warps; i++) {
            sum += mem_share_by_warps[i];
        }
    }

    return sum;
}

__global__ static void layernorm_forward_kernel_v2(float* out, const float* inp,
                                           const float* weight, const float* bias,
                                           int rows, int C, float eps) {
    int row = blockIdx.x;
    if (row < rows) {
        __shared__ float tmp[MAX_WARPS_PER_LINE];
        __shared__ float mean;
        __shared__ float rstd;

        const float* x = inp + row * C;
        float* y = out + row * C;
        float sum = 0.0f;
        for (int c = threadIdx.x; c < C; c+= blockDim.x) sum += x[c];

        float total_sum = blockSum(sum, tmp);
        if(threadIdx.x == 0) {
            mean = total_sum / static_cast<float>(C);
        }
        __syncthreads();

        float var = 0.0f;
        for (int c = threadIdx.x; c < C; c+= blockDim.x) {
            float d = x[c] - mean;
            var += d * d;
        }

        float total_var = blockSum(var, tmp);
        if (threadIdx.x == 0) {
            total_var /= static_cast<float>(C);
            rstd = 1.0f / std::sqrt(total_var + eps);
        }
        __syncthreads();

        for (int c = threadIdx.x; c < C; c+= blockDim.x) {
            y[c] = (x[c] - mean) * rstd * weight[c] + bias[c];
        }
    }
}

void layernorm_forward(const int version, float* d_out, const float* d_inp,
                        const float* d_weight, const float* d_bias,
                        const int rows, const int C, const float eps) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            layernorm_forward_kernel<<<grid, block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }

        case 2: {
            //cada bloco trata agora uma linha em vez de ser 1 thread por linha por isso percessimos de o número de blocos
            //se já igual ao número de linhas
            int threads_per_block = 128;
            int num_block = rows;
            layernorm_forward_kernel_v2<<<num_block, threads_per_block>>>(d_out, d_inp, d_weight, d_bias, rows, C, eps);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}

