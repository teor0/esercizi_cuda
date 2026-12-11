// Copyright 2014, Cranfield University
// All rights reserved
// Author: Michał Czapiński (mczapinski@gmail.com)
//
// Demonstrates the use of page-locked host memory (to speed up CPU-GPU transfers).
// Also demonstrates handling of 2D arrays: allocating row-aligned arrays (to meet the
// global memory coalescing requirements), and the use of cudaMemcpy2D routine.

#include <iostream>
#include <cuda_runtime.h>
#include <helper_cuda.h>
#include <helper_timer.h>

// Matrix dimensions.
const int COLS = 4000;
const int ROWS = 4096;

// TODO(later) Play with different COLS values.
// What happens if it naturaly meets the alignment requirements (multiple of 128)?
// What happens if it does not? What happens if COLS becomes small? Why?

/*
con COLS < 128, il throughput GB/s passa da 12-13 GB/s per tutto, a 8GB/s per tutti i trasferimenti tranne row-aligned con Memcpy2D 
che resta a circa 10GB/s.
se COLS vicino a 128 ma minore, a 6-7 GB/s per tutto con valori piccolo minori di 128 questo perché
il padding pesa molto in proporzione.
Con COLS multiplo di 128 il pitch coincide con COLS e le prestazioni stanno tutte attorno a 12-13 GB/s
*/ 



int main(int argc, char** argv) {

// ----------------------- Host memory initialisation ----------------------- //

  // TODO Allocate h_A in page-locked memory.
  float* h_A = 0;
  checkCudaErrors(cudaHostAlloc((void**) &h_A, ROWS*COLS*sizeof(float), cudaHostAllocDefault));

  // h_B is allocated in pageable memory.
  float* h_B = new float[ROWS * COLS];


  // TODO Uncomment when h_A is properly allocated.
 srand(time(0));
 for (int row = 0; row < ROWS; ++row) {
   for (int col = 0; col < COLS; ++col) {
     int idx = row * COLS + col;
     h_A[idx] = static_cast<float>(rand()) / RAND_MAX;
     h_B[idx] = static_cast<float>(rand()) / RAND_MAX;
   }
 }

// ---------------- Device memory allocation (no alignment) ----------------- //

  checkCudaErrors(cudaSetDevice(gpuGetMaxGflopsDeviceId()));

  // Allocate global memory on the GPU.
  float *d_A, *d_B;

  const size_t BYTES = ROWS * COLS * sizeof(float);
  checkCudaErrors(cudaMalloc((void**) &d_A, BYTES));
  checkCudaErrors(cudaMalloc((void**) &d_B, BYTES));

// ----------------- Upload data to the GPU (no alignment) ------------------ //

  std::cout << "Uploading linear data to the GPU (cudaMemcpy)" << std::endl;

  StopWatchInterface* timer = 0;
  sdkCreateTimer(&timer);

  timer->start();
  checkCudaErrors(cudaMemcpy(d_A, h_A, BYTES, cudaMemcpyHostToDevice));

  timer->stop();
  std::cout << "Page-locked memory: " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl;

  timer->reset();
  timer->start();
  checkCudaErrors(cudaMemcpy(d_B, h_B, BYTES, cudaMemcpyHostToDevice));

  timer->stop();
  std::cout << "Pageable memory:    " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl << std::endl;

// --------------- Download data from the GPU (no alignment) ---------------- //

  std::cout << "Downloading linear data from the GPU (cudaMemcpy)" << std::endl;

  timer->reset();
  timer->start();
  checkCudaErrors(cudaMemcpy(h_A, d_A, BYTES, cudaMemcpyDeviceToHost));
  timer->stop();

  std::cout << "Page-locked memory: " << timer->getTime() << " ms ("
        << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl;

  timer->reset();
  timer->start();
  checkCudaErrors(cudaMemcpy(h_B, d_B, BYTES, cudaMemcpyDeviceToHost));
  timer->stop();

  std::cout << "Pageable memory:    " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl << std::endl;

// --------------- Device memory allocation (with alignment) ---------------- //

  checkCudaErrors(cudaFree(d_A));
  checkCudaErrors(cudaFree(d_B));

  // TODO Allocate d_A and d_B with correct row allignment.
  size_t pitch_A=0;
  checkCudaErrors(cudaMallocPitch((void**) &d_A, &pitch_A, COLS*sizeof(float), ROWS));
  pitch_A/= sizeof(float);
  std::cout << "Pitch di dimensioni: " << pitch_A << std::endl;
  size_t pitch_B=0;
  checkCudaErrors(cudaMallocPitch((void**) &d_B, &pitch_B, COLS*sizeof(float), ROWS));
  pitch_B/= sizeof(float);
 

// ---------------- Upload data to the GPU (with alignment) ----------------- //

  std::cout << "Uploading row-aligned data to the GPU (cudaMemcpy2D)" << std::endl;

  timer->reset();
  timer->start();
  // TODO Upload h_A to the GPU using cudaMemcpy2D.
  checkCudaErrors(cudaMemcpy2D(d_A, pitch_A*sizeof(float), h_A, COLS*sizeof(float),
                                COLS*sizeof(float),ROWS, cudaMemcpyHostToDevice));

  timer->stop();
  std::cout << "Page-locked memory: " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl;

  timer->reset();
  timer->start();
  // TODO Upload h_B to the GPU using cudaMemcpy2D.
   checkCudaErrors( cudaMemcpy2D(d_B, pitch_B*sizeof(float), h_B, COLS*sizeof(float),
                                COLS*sizeof(float),ROWS, cudaMemcpyHostToDevice));

  timer->stop();
  std::cout << "Pageable memory:    " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl << std::endl;

// -------------- Download data from the GPU (with alignment) --------------- //

  std::cout << "Downloading row-aligned data from the GPU (cudaMemcpy2D)" << std::endl;

  timer->reset();
  timer->start();
  // TODO Download d_A from the GPU using cudaMemcpy2D.
  checkCudaErrors( cudaMemcpy2D(h_A, COLS*sizeof(float), d_A, pitch_A*sizeof(float),
                                COLS*sizeof(float),ROWS, cudaMemcpyDeviceToHost));

  timer->stop();
  std::cout << "Page-locked memory: " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl;

  timer->reset();
  timer->start();
  // TODO Download d_B from the GPU using cudaMemcpy2D.
  checkCudaErrors(cudaMemcpy2D(h_B, COLS*sizeof(float), d_B, pitch_B*sizeof(float),
                                COLS*sizeof(float),ROWS, cudaMemcpyDeviceToHost));

  timer->stop();
  std::cout << "Pageable memory:    " << timer->getTime() << " ms ("
      << 1e-6 * BYTES / timer->getTime() << " GB/s)" << std::endl;

// ------------------------------- Cleaning up ------------------------------ //

  delete timer;

  // TODO Deallocate d_A, d_B, and h_A correctly
  checkCudaErrors(cudaFreeHost(h_A));
  checkCudaErrors(cudaFree(d_A));
  checkCudaErrors(cudaFree(d_B));

  delete[] h_B;

  // Required for cuda-memcheck to detect leaks correctly.
  checkCudaErrors(cudaDeviceReset());
  return 0;
}
