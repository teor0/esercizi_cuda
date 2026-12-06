/*
Given an input array {a0, a1, …, an-1} in pointer d_a, store the
reversed array {an-1, an-2, …, a0} in pointer d_b
Only one thread block launched, to reverse an array of size
N = numThreads = 256 elements
All you have to do is implement the body of the
kernel “reverseArrayBlock()”
Each thread moves a single element to reversed position
Read input from d_a pointer
Store output in reversed location in d_b pointer
*/

#include <cuda.h>
#include <cuda_runtime.h>  // For CUDA runtime API
#include <helper_cuda.h>  // For checkCudaError macro
#include <stdio.h>

const int N=256;

const dim3 BLOCK_DIM=256;

__global__ void ReverseArray(int N,double *d_a, double *d_b){



    int tid = threadIdx.x;
    if(tid<N)
        d_b[N-1-tid]=d_a[tid];
    // versione con shared memory
    /*
    __shared__ int s_data[N];
    int tid = threadIdx.x;
    s_data[tid] = d_a[tid];              // load into shared memory
    __syncthreads();                     // wait until the whole block has loaded
    d_b[tid] = s_data[N - 1 - tid];      // write reversed order
    */

}

int main(int argc, char** argv){
    
    double *h_a= (double*) malloc(N*sizeof(double));
    double *h_b= (double*) malloc(N*sizeof(double));

    for(int i=0; i<N; i++)
        h_a[i]=i*10.00;

    double *d_a;
    double *d_b;

    checkCudaErrors(cudaMalloc(&d_a,N*sizeof(double)));
    checkCudaErrors(cudaMalloc(&d_b,N*sizeof(double)));

    cudaMemcpy(d_a,h_a,N*sizeof(double),cudaMemcpyHostToDevice);

    //const dim3 GRID_DIM=(N-BLOCK_DIM.x+1)/BLOCK_DIM.x;

    //NON è GRID_DIM in questo caso. Singolo blocco
    ReverseArray<<<1,BLOCK_DIM>>>(N,d_a,d_b);
    checkCudaErrors(cudaDeviceSynchronize());

    checkCudaErrors(cudaMemcpy(h_b,d_b,N*sizeof(double),cudaMemcpyDeviceToHost));

    printf("Verifica riordinamento\n");
    int ok=1;
    for (int i = 0; i < N; ++i){
        printf("h_a[%d]= %f\n",N-1-i,h_a[N-1-i]);
        printf("h_b[%d]= %f\n",i,h_b[i]);
        if(h_b[i] != h_a[N-1-i]){
            ok=0;
            break;
        }
    }
    if(ok)
        printf("Verifica riuscita");   
    else 
        printf("Verifica fallita\n"); 
    free(h_a);
    free(h_b);
    cudaFree(d_a);
    cudaFree(d_b);


    return 0;
}