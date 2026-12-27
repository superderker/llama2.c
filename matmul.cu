#include <cuda_runtime.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void matmul_kernel(float* xout, float* x, float* w, int n, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) {
        float val = 0.0f;
        for (int j = 0; j < n; j++) {
            val += w[i * n + j] * x[j];
        }
        xout[i] = val;
    }
}

// non optimized version
extern "C" void matmul_kernel_launcher(float* xout, float* x, float* w, int n, int d) {
    float* xout_g;
    float* x_g;
    float* w_g;
    cudaMalloc(&xout_g, d * sizeof(float));
    cudaMalloc(&x_g, n * sizeof(float));
    cudaMalloc(&w_g, n * d * sizeof(float));

    cudaMemcpy(x_g, x, n * sizeof(float), cudaMemcpyHostToDevice);
    cudaMemcpy(w_g, w, d * n * sizeof(float), cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (d + threadsPerBlock - 1) / threadsPerBlock;

    matmul_kernel<<<blocksPerGrid, threadsPerBlock>>>(xout_g, x_g, w_g, n, d);

    cudaMemcpy(xout, xout_g, d * sizeof(float), cudaMemcpyDeviceToHost);

    cudaFree(xout_g);
    cudaFree(x_g);
    cudaFree(w_g);
}

// optimized gpu code with weights stored on device
static float* xout_g_opt = NULL;
static float* x_g_opt = NULL;
static float* w_base_host = NULL;
static float* w_base_ongpu = NULL;

extern "C" void init_gpu(float* w_host, size_t w_bytes, int max_n, int max_d) {
    w_base_host = w_host;
    cudaMalloc(&w_base_ongpu, w_bytes);
    cudaMemcpy(w_base_ongpu, w_host, w_bytes, cudaMemcpyHostToDevice);

    cudaMalloc(&x_g_opt, max_n * sizeof(float));
    cudaMalloc(&xout_g_opt, max_d * sizeof(float));
}

extern "C" void free_gpu() {
    cudaFree(w_base_ongpu);
    cudaFree(x_g_opt);
    cudaFree(xout_g_opt);
}

extern "C" void matmul_kernel_launcher_opt(float* xout, float* x, float* w, int n, int d) {
    float* w_g = w_base_ongpu + (w - w_base_host);
    cudaMemcpy(x_g_opt, x, n*sizeof(float), cudaMemcpyHostToDevice);

    int threadsPerBlock = 256;
    int blocksPerGrid = (d + threadsPerBlock - 1) / threadsPerBlock;

    matmul_kernel<<<blocksPerGrid, threadsPerBlock>>>(xout_g_opt, x_g_opt, w_g, n, d);

    cudaMemcpy(xout, xout_g_opt, d*sizeof(float), cudaMemcpyDeviceToHost);
}
