
#include <cuda_runtime.h>
#include <cstdlib>
#include <iostream>
#include "project.h"

__device__ static float gelu_forward_aux(float x) {
    constexpr float sqrt_2_over_pi = 0.7978845608028654f;
    float cube = 0.044715f * x * x * x;
    return 0.5f * x * (1.0f + std::tanh(sqrt_2_over_pi * (x + cube)));
}

__global__ static void gelu_forward_kernel(float* out, const float* inp, const int N) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < N) {
        out[index] = gelu_forward_aux(inp[index]);
    }
}

__global__ static void gelu_forward_kernel_v2(float* out, const float* inp, const int N4) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;

    const float4* inp_4 = reinterpret_cast<const float4*>(inp);
    float4* out_4 = reinterpret_cast<float4*>(out);

    if (index < N4) {
        float4 values = inp_4[index];
        float4 out_values;

        out_values.x = gelu_forward_aux(values.x);
        out_values.y = gelu_forward_aux(values.y);
        out_values.z = gelu_forward_aux(values.z);
        out_values.w = gelu_forward_aux(values.w);

        out_4[index] = out_values;
    }
}

void gelu_forward(const int version, float* d_out, const float* d_inp, const int N) {
    constexpr int block = 256; // TODO: test with other values
    const int grid = (N + block - 1) / block;
    const int n4 = N / 4;
    const int grid_4 = (n4 + block - 1) / block;

    switch (version) {
        case 1:
            gelu_forward_kernel<<<grid, block>>>(d_out, d_inp, N);
            break;
        case 2:
            gelu_forward_kernel_v2<<<grid_4, block>>>(d_out, d_inp, n4);
            break;
        default:
            std::cerr << "Unknown version number " << version << std::endl;
            std::exit(1);
    }
    CUDA_CHECK(cudaGetLastError());
}
