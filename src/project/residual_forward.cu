
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

__global__ static void residual_forward_kernel(float* out, const float* a, const float* b, const int N) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        out[index] = a[index] + b[index];
    }
}

__global__ static void residual_forward_kernel_v2(float* out, const float* a, const float* b, const int N4) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    const float4* a_4 = reinterpret_cast<const float4*>(a);
    const float4* b_4 = reinterpret_cast<const float4*>(b);
    float4* out_4 = reinterpret_cast<float4*>(out);

    if (index < N4) {
        float4 values_a = a_4[index];
        float4 values_b = b_4[index];
        float4 values_out;
        values_out.x = values_a.x + values_b.x;
        values_out.y = values_a.y + values_b.y;
        values_out.z = values_a.z + values_b.z;
        values_out.w = values_a.w + values_b.w;
        out_4[index] = values_out;
    }
}


void residual_forward(const int version, float* d_out, const float* d_a, const float* d_b, const int N) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;

    const int n4 = N / 4;
    const int grid_4 = (n4 + block - 1) / block;

    switch (version) {
        case 1:
            residual_forward_kernel<<<grid, block>>>(d_out, d_a, d_b, N);
            break;
        case 2:
            residual_forward_kernel_v2<<<grid_4, block>>>(d_out, d_a, d_b, n4);
            break;
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());

}
