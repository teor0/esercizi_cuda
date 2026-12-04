// Copyright 2014, Cranfield University
// All rights reserved
// Author: Michał Czapiński (mczapinski@gmail.com)
// Demonstrates the most basic CUDA concepts on the example
// of single precision AXPY operation.
// AXPY stands for y = y + alpha * x, where x, and y are vectors.

#include <iostream>
#include <cuda.h>
#include <cuda_runtime.h>  // For CUDA runtime API
#include <helper_cuda.h>  // For checkCudaError macro
#include <helper_timer.h>  // For CUDA SDK timers
#include <stdio.h>

const int N = 15 * 1024 * 1024; 
const dim3 BLOCK_DIM = 256;

void CpuSaxpy(int n, float alpha, const float* x, float* y) {
  for (int i = 0; i < n; ++i) {
    y[i] += alpha * x[i];
  }
}

__global__ void GpuSaxpy(int n, float alpha, const float* x, float* y) {
  int idx =threadIdx.x+blockIdx.x*blockDim.x;
  if(idx<n){
    y[idx]+=alpha*x[idx];
  }
}

__global__ void GpuSaxpyMulti(int n, float alpha, const float* x, float* y) {
  int idx=threadIdx.x+blockIdx.x*blockDim.x;
  int thread_count= gridDim.x*blockDim.x;
  for(; idx<n; idx+=thread_count){
    y[idx]+=alpha*x[idx];
  }
}

int main(int argc, char** argv) {


  float* h_x = new float[N];
  float* h_y = new float[N];

  std::fill_n(h_x, N, 1.0f); 
  for (int i = 0; i < N; ++i) {
    h_y[i] = 0.33f * (i + 1);
  }


  float* d_x = 0;
  float* d_y = 0;
  cudaMalloc((void**) &d_x,N*sizeof(float));
  cudaMalloc((void**) &d_y,N*sizeof(float));

  cudaMemcpy(d_x, h_x, N * sizeof(float), cudaMemcpyHostToDevice);
  cudaMemcpy(d_y, h_y, N * sizeof(float), cudaMemcpyHostToDevice);


  StopWatchInterface* timer = 0;
  sdkCreateTimer(&timer);

  timer->start();
  CpuSaxpy(N, 0.25f, h_x, h_y);
  CpuSaxpy(N, -10.5f, h_x, h_y); 

  timer->stop();
  std::cout << "CPU time: " << timer->getTime() << " ms." << std::endl;

  cudaDeviceProp deviceProp;
  int deviceCount = 0;
  cudaError_t error_id = cudaGetDeviceProperties(&deviceProp, deviceCount);
  if (error_id != cudaSuccess) {
        printf("cudaGetDeviceCount returned %d\n-> %s\n", static_cast<int>(error_id), cudaGetErrorString(error_id));
        printf("Result = FAIL\n");
        exit(EXIT_FAILURE);
  }
  int SM = deviceProp.multiProcessorCount;
  const dim3 GRID_DIM((N + BLOCK_DIM.x - 1) / BLOCK_DIM.x);
  int numBlocks = (((int)GRID_DIM.x + SM - 1) / SM) * SM;

  //utilizzare sdkCreateTimer per CUDA come visto è molto costoso.
  //di seguito l'implementazione avanzata del timiing dell'esecuzione GPU:
  cudaEvent_t start, stop;
  //timer->reset();
  //timer->start();
  cudaEventCreate(&start);
  cudaEventCreate(&stop);
  cudaEventRecord(start,0); //0 è il default stream, ricorda
  
  //versione corretta che usa le dimensioni giuste
  //        n° blocchi, n° thread in blocco
  GpuSaxpy<<<numBlocks, BLOCK_DIM>>>(N, 0.25f, d_x, d_y);
  GpuSaxpy<<<numBlocks, BLOCK_DIM>>>(N, -10.5f, d_x, d_y);

  // This should work as well.
  //GpuSaxpyMulti<<<GRID_DIM, BLOCK_DIM>>>(N, 0.25f, d_x, d_y);
  //GpuSaxpyMulti<<<GRID_DIM, BLOCK_DIM>>>(N, -10.5f, d_x, d_y);

  // CPU has to explicitly wait for the device to complete
  // in order to get meaningful time measurement.
  //questo va commentato se si utilizza cudaEvent per cronometrare l'esecuzione
  //checkCudaErrors(cudaDeviceSynchronize());
  cudaEventRecord(stop,0);
  cudaEventSynchronize(stop);
  float time;
  cudaEventElapsedTime(&time,start,stop);
  std::cout << "GPU time: " << time << " ms." << std::endl;
  
  //timer->stop();
  //std::cout << "GPU time: " << timer->getTime() << " ms." << std::endl;

  // TODO Download the resulting vector d_y from the device and store it in h_x.
  cudaMemcpy(h_x,d_y, N*sizeof(float),cudaMemcpyDeviceToHost);
  //altri 60MB trasferiti

  // cudaMemcpy is synchronous, i.e. it will wait for any computation on the GPU to
  // complete before any data is copied (as if cudaDeviceSynchronize() was called before).

  // Now let's check if the results are the same.
  float diff = 0.0f;
  for (int i = 0; i < N; ++i) {
    diff = std::max(diff, std::abs(h_x[i] - h_y[i]));
  }
  std::cout << "Max diff = " << diff << std::endl;  // Should be (very close to) zero.

// ------------------------------- Cleaning up ------------------------------ //

  delete timer;
  delete[] h_x;
  delete[] h_y;

  // TODO Don't forget to free host and device memory!
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(d_x);
  cudaFree(d_y);

  return 0;
}
