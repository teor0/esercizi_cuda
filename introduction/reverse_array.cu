/*
Esercizio ricostruito dal file: Hands-on CUDA exercises di Nvidia
di cui però non ho ritrovato il sorgente.
Traccia: reverse array
Given an input array {a0, a1, …, an-1} in pointer d_a, store the
reversed array {an-1, an-2, …, a0} in pointer d_b
VARIANTE 1:
Only one thread block launched, to reverse an array of size N = numThreads = 256 elements
Each thread moves a single element to reversed position
Note:
    Read input from d_a pointer
    Store output in reversed location in d_b pointer

VARIANTE 2:
Multiple 256-thread blocks launched. To reverse an array of size N, N/256 blocks
Note that now you must compute both:
    The reversed location within the block
    The reversed offset to the start of the block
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
}

__global__ void ReverseArrayMulti(int N,double *d_a, double *d_b){
    int tid = threadIdx.x+blockIdx.x*blockDim.x; //INDICE GLOBALE NEL BLOCCO
    if(tid<N)
        d_b[N-1-tid]=d_a[tid];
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

    const dim3 GRID_DIM=N/BLOCK_DIM.x;

    // Singolo blocco
    //ReverseArray<<<1,BLOCK_DIM>>>(N,d_a,d_b);
    // Multiblocco
    ReverseArrayMulti<<<GRID_DIM,BLOCK_DIM>>>(N,d_a,d_b);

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