// Source esercizio: https://www.olcf.ornl.gov/cuda-training-series/
// Esercizio modificato rispetto al codice fornito in origine.
#include <stdio.h>
#include <cuda.h>
#include <cuda_runtime.h>  // For CUDA runtime API
#include <helper_cuda.h>  // For checkCudaError macro
#include <helper_timer.h>  // For CUDA SDK timers


const int DSIZE = 4096;
const int block_size = 16;
const float A_val = 1.0f;
const float B_val = 2.0f;

// matrix multiply (naive) kernel: C = A * B
__global__ void mmul(const float *A, const float *B, float *C, int ds) {

    int idx = threadIdx.x+blockDim.x*blockIdx.x; // thread che si spostano sulle colonne
    int idy = threadIdx.y+blockDim.y*blockIdx.y; // thread che si spostano sulle righe
    if ((idx < ds) && (idy < ds)){
      float temp = 0;
      for (int i = 0; i < ds; i++)
        temp += A[idy*ds+i] * B[i*ds+idx];   // dot product of row and column
      C[idy*ds+idx] = temp;
    }
}

int main(){

  float *h_A, *h_B, *h_C, *d_A, *d_B, *d_C;

  h_A = new float[DSIZE*DSIZE];
  h_B = new float[DSIZE*DSIZE];
  h_C = new float[DSIZE*DSIZE];
  for (int i = 0; i < DSIZE*DSIZE; i++){
    h_A[i] = A_val;
    h_B[i] = B_val;
    h_C[i] = 0;
  }

  // Allocate device memory and copy input data over to GPU
  checkCudaErrors(cudaMalloc(&d_A, DSIZE*DSIZE*sizeof(float)));
  checkCudaErrors(cudaMalloc(&d_B, DSIZE*DSIZE*sizeof(float)));
  checkCudaErrors(cudaMalloc(&d_C, DSIZE*DSIZE*sizeof(float)));
  checkCudaErrors(cudaMemcpy(d_A, h_A, DSIZE*DSIZE*sizeof(float), cudaMemcpyHostToDevice));
  checkCudaErrors(cudaMemcpy(d_B, h_B, DSIZE*DSIZE*sizeof(float), cudaMemcpyHostToDevice));

  // Launch kernel
  dim3 block(block_size, block_size);
  dim3 grid((DSIZE+block.x-1)/block.x, (DSIZE+block.y-1)/block.y);

  cudaEvent_t start_cpu, stop_cpu;
  cudaEventCreate(&start_cpu);
  cudaEventCreate(&stop_cpu);
  cudaEventRecord(start_cpu,0);

  mmul<<<grid, block>>>(d_A, d_B, d_C, DSIZE);
  cudaEventRecord(stop_cpu,0);
  checkCudaErrors(cudaEventSynchronize(stop_cpu));
  float time;
  cudaEventElapsedTime(&time,start_cpu,stop_cpu);
  printf("GPU time: %.3f ms. \n", time);

  // Copy results back to host
  checkCudaErrors(cudaMemcpy(h_C, d_C, DSIZE*DSIZE*sizeof(float), cudaMemcpyDeviceToHost));

  // Verify results
  for (int i = 0; i < DSIZE*DSIZE; i++) if (h_C[i] != A_val*B_val*DSIZE) {
    printf("mismatch at index %d, was: %f, should be: %f\n", i, h_C[i], A_val*B_val*DSIZE);
    return -1;
  }
  printf("Success!\n");

  return 0;
}

