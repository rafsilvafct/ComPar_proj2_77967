// Softmax forward: numerically-stable row-wise softmax. Sized in the
// standalone test below to match one attention head's score-matrix row
// shape (rows = B*NH*T, C = T) so the benchmark number is representative
// of what this op costs inside the actual attention computation.

#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include <cfloat>
#include "project.h"

#define MAX_WARPS_PER_LINE 4

__global__ static void softmax_forward_kernel(float* out, const float* inp, int rows, int C) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) {
        const float* x = inp + row * C;
        float* y = out + row * C;
        float maxv = x[0];
        for (int c = 1; c < C; c++) if (x[c] > maxv) maxv = x[c];
        float sum = 0.0f;
        for (int c = 0; c < C; c++) {
            float e = std::exp(x[c] - maxv);
            y[c] = e;
            sum += e;
        }
        for (int c = 0; c < C; c++) y[c] /= sum;
    }
}

__device__ float block_max(float value, float* mem_share_by_warps) {
    int num_thread_in_warp = threadIdx.x % warpSize;
    int num_warp  = threadIdx.x / warpSize;

    for(int delta = warpSize/2; delta > 0; delta = delta/2) {
        value = max(value, __shfl_down_sync(0xffffffff, value, delta));
    }

    if(num_thread_in_warp == 0) {
        mem_share_by_warps[num_warp] = value;
    }
    __syncthreads();

    float max_v = mem_share_by_warps[0];
    if(threadIdx.x == 0) {
        int num_warps = (blockDim.x + warpSize - 1) / warpSize;
        for (int i = 1; i < num_warps; i++) {
            max_v = max(max_v, mem_share_by_warps[i]);
        }
    }

    return max_v;
}

__device__ float block_sum(float value, float* mem_share_by_warps) {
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

__global__ static void softmax_forward_kernel_v2(float* out, const float* inp, int rows, int C) {
    int row = blockIdx.x;
    if (row < rows) {
        __shared__ float maxv;
        __shared__ float sum;
        __shared__ float tmp[MAX_WARPS_PER_LINE];

        const float* x = inp + row * C;
        float* y = out + row * C;

        float maxv_local = -FLT_MAX;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            if (x[c] > maxv_local) maxv_local = x[c];
        }

        maxv_local = block_max(maxv_local, tmp);
        if(threadIdx.x == 0) {
            maxv = max(maxv, maxv_local);
        }
        __syncthreads();

        float sum_local = 0.0f;
        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            float e = std::exp(x[c] - maxv);
            y[c] = e;
            sum_local += e;
        }

        sum_local = block_sum(sum_local, tmp);
        if (threadIdx.x == 0) {
            sum = sum_local;
        }
        __syncthreads();

        for (int c = threadIdx.x; c < C; c += blockDim.x) {
            y[c] /= sum;
        }
    }
}

void softmax_forward(const int version, float* d_out, const float* d_inp, const int rows, const int C) {
    switch (version) {
        case 1: {
            int block = 128;
            int grid = (rows + block - 1) / block;
            softmax_forward_kernel<<<grid, block>>>(d_out, d_inp, rows, C);
            break;
        }

        case 2: {
            int num_threads_per_block = 128;
            int num_blocks = rows;
            softmax_forward_kernel_v2<<<num_blocks, num_threads_per_block>>>(d_out, d_inp, rows, C);
            break;
        }
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
