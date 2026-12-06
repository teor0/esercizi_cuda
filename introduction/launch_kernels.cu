/*
Esercizio ricostruito dal file: Hands-on CUDA exercises di Nvidia
di cui però non ho ritrovato il sorgente.
Traccia: launching kernels
Part 1: Allocate device memory for the result of the kernel
using pointer d_a.
Part 2: Configure and launch the kernel using a 1-D grid of 1-D
thread blocks.
Part 3: Have each thread set an element of d_a as follows:
idx = blockIdx.x*blockDim.x + threadIdx.x
d_a[idx] = 1000*blockIdx.x + threadIdx.x
Part 4: Copy the result in d_a back to the host pointer h_a.
Part 5: Verify that the result is correct.
*/

#include <cuda.h>
#include <cuda_runtime.h>  // For CUDA runtime API
#include <helper_cuda.h>  // For checkCudaError macro
#include <stdio.h>

const int N=500;
const dim3 BLOCK_DIM=256;

// Part 3
__global__ void GpuKernel(int n, int* x){
    int idx = blockIdx.x*blockDim.x + threadIdx.x;
    if(idx<n)
        x[idx] = 1000*blockIdx.x + threadIdx.x;
}


int main(int argc, char** argv){

    int *h_a= (int*) malloc(N*sizeof(int));

    // Part 1
    int *d_a;
    checkCudaErrors(cudaMalloc(&d_a,N*sizeof(int)));

    cudaMemcpy(d_a,h_a, N*sizeof(int), cudaMemcpyHostToDevice);

    // Part 2
    const dim3 GRID_DIM=((N + BLOCK_DIM.x - 1) / BLOCK_DIM.x);

    GpuKernel<<<GRID_DIM,BLOCK_DIM>>>(N,d_a);

    checkCudaErrors(cudaDeviceSynchronize());

    // Part 4
    checkCudaErrors(cudaMemcpy(h_a,d_a,N*sizeof(int),cudaMemcpyDeviceToHost));

    // Part 5
    for (int i = 0; i < N; ++i){
        printf("%d ", h_a[i]);
        if (i==N-1)
            printf("\n");
    }

    free(h_a);
    cudaFree(d_a);

    return 0;
}