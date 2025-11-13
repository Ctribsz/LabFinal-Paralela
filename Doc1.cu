#include <stdio.h>
#include <cuda.h>
#include <curand_kernel.h>

__global__ void printGalaxyStars() {
    extern __shared__ float sum_brightness[];
    
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    curandState state;
    curand_init(1234, idx, 0, &state);

    int brillo = curand(&state) % 10;

    sum_brightness[threadIdx.x] = brillo;


    __syncthreads();

    for (unsigned int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            sum_brightness[threadIdx.x] += sum_brightness[threadIdx.x + s];
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        float mean_brightness = sum_brightness[0] / blockDim.x;
        printf("Galaxia %d - Brillo promedio: %f!\n", blockIdx.x, mean_brightness);
    }
}

int main(void) {
    printGalaxyStars<<<10, 10>>>();
    
    cudaDeviceSynchronize();
    
    return 0;
}