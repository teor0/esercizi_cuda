/*
Esercizio ricostruito dal file: Hands-on CUDA exercises di Nvidia
di cui però non ho ritrovato il sorgente.
Traccia: Copying between host and device
Part 1: Allocate memory for pointers d_a and d_b on the device.
Part 2: Copy h_a on the host to d_a on the device.
Part 3: Do a device to device copy from d_a to d_b.
Part 4: Copy d_b on the device back to h_a on the host.
Part 5: Free d_a and d_b on the device.
Bonus: Experiment with cudaMallocHost in place of malloc for allocating h_a.
*/
#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>  // For CUDA runtime API
#include <helper_cuda.h>  // For checkCudaError macro
#include <stdio.h>


const int N=50; 
const dim3 BLOCK_DIM = 256;

__global__ void GpuPrint(int n, const float* x){
    int idx =threadIdx.x+blockIdx.x*blockDim.x;
    if(idx<n){
       printf("%f ", x[idx]);
       if(idx==n-1)
        printf("\n");
    }
}


int main(int argc, char** argv){
    
    cudaDeviceProp deviceProp;
    int deviceCount = 0;
    cudaError_t error_id = cudaGetDeviceProperties(&deviceProp, deviceCount);
    if (error_id != cudaSuccess) {
            printf("cudaGetDeviceCount returned %d\n-> %s\n", static_cast<int>(error_id), cudaGetErrorString(error_id));
            printf("Result = FAIL\n");
            exit(EXIT_FAILURE);
    }
    int SM = deviceProp.multiProcessorCount;
    const dim3 GRID_DIM=((N + BLOCK_DIM.x - 1) / BLOCK_DIM.x);
    int numBlocks = (((int)GRID_DIM.x + SM - 1) / SM) * SM;

    
    float *h_a= (float*) malloc(N*sizeof(float));
    // Bonus
    //float *h_a;
    //cudaMallocHost((void**) &h_a, N*sizeof(float));
    float *result = (float *)malloc(N * sizeof(float));
    for (int i = 0; i < N; ++i) {
        h_a[i] = 0.33f * (i + 1);
        printf("%f ", h_a[i]);
        if (i==N-1)
            printf("\n");
    }

    // Part 1
    float *d_a, *d_b;


    checkCudaErrors(cudaMalloc((void**) &d_a,N*sizeof(float)));
    checkCudaErrors(cudaMalloc((void**) &d_b,N*sizeof(float)));

    // Part 2
    cudaMemcpy(d_a,h_a,N*sizeof(float),cudaMemcpyHostToDevice); 

    //cosa succede se stampo? l'esecuzione dei thread nel kernel non è ORDINATA
    GpuPrint<<<numBlocks,BLOCK_DIM>>>(N,d_a);
    // stampa ORDINATA:
    checkCudaErrors(cudaMemcpy(result, d_a, N * sizeof(float), cudaMemcpyDeviceToHost));
    printf("ordinata:");
    for (int i = 0; i < N; ++i){
        printf("%f ", result[i]);
        if (i==N-1)
            printf("\n");
    }
    
    checkCudaErrors(cudaDeviceSynchronize());

    // Part 3
    cudaMemcpy(d_b,d_a,N*sizeof(float),cudaMemcpyDeviceToDevice);

    GpuPrint<<<numBlocks,BLOCK_DIM>>>(N,d_b);

    checkCudaErrors(cudaDeviceSynchronize());

    // Part 4
    cudaMemcpy(h_a,d_b,N*sizeof(float),cudaMemcpyDeviceToHost);

    checkCudaErrors(cudaDeviceSynchronize());

    // Part 5
    delete[] h_a;
    //cudaFree(h_a);
    delete[] result;
    cudaFree(d_a);
    cudaFree(d_b);


    return 0;
}