/*
Variante esercizio reverse array con shared memory
*/
#include <cuda.h>
#include <cuda_runtime.h>  // For CUDA runtime API
#include <helper_cuda.h>  // For checkCudaError macro
#include <stdio.h>

const int N=256;

const dim3 BLOCK_DIM=256;

__global__ void ReverseArray(double *d_a, double *d_b){
    __shared__ int s_data[N];
    int tid = threadIdx.x;
    s_data[tid] = d_a[tid];              // load into shared memory
    __syncthreads();                     // wait until the whole block has loaded
    d_b[tid] = s_data[N - 1 - tid];      // write reversed order
}

__global__ void ReverseArrayMulti(double *d_b, const double *d_a){

    //in questo caso ci si muovo dentro il blocco per copiare i valori
    //di d_a. mentre per effettuare il reverse ci si muovo nella griglia!
    //Reversed location within the block: blockDim.x - 1 - threadIdx.x
    
    extern __shared__ double s_data[];    
    int local_tid  = threadIdx.x + blockDim.x * blockIdx.x;
    s_data[threadIdx.x] = d_a[local_tid];
    __syncthreads();

    //Reversed offset of the block, plus reversed location within the block
    int out =  threadIdx.x +  blockDim.x * (gridDim.x - 1 - blockIdx.x);;
    
    d_b[out] = s_data[blockDim.x - 1 - threadIdx.x];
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

    // Singolo blocco
    //ReverseArray<<<1,BLOCK_DIM>>>(N,d_a,d_b);
    // Multiblocco
    const dim3 GRID_DIM= N / BLOCK_DIM.x;          // si assume N % 256 == 0
    size_t sharedBytes = BLOCK_DIM.x * sizeof(double);
    ReverseArrayMulti<<<GRID_DIM, BLOCK_DIM, sharedBytes>>>(d_b, d_a);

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