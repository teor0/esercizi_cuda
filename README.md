# Soluzioni esercizi CUDA

| Directory      | Contenuto                                                  |
|----------------|------------------------------------------------------------|
| `introduction` | `deviceQuery`, hello world, somma di matrici               |
| `reduction`    | riduzione parallela, versioni da `v0` a `v10`              |
| `performance`  | trasferimenti di memoria, coalescing, bank conflicts, divergenza |
| `matvec`       | prodotto matrice-vettore (1 thread, blocchi 1D/2D, cuBLAS) |
| `common`       | header di supporto (`helper_cuda.h`, `helper_timer.h`, ...) |

## Ambiente

```bash
module load gnu cuda cmake
module li #per informazioni

```

## Compilazione

```bash
cmake -B build
make -C build
```

Per una GPU diversa, indicare la compute capability (default: 75):

```bash
cmake -B build -DCMAKE_CUDA_ARCHITECTURES=80
```

Di default gli header di supporto vengono presi da `common/`. In alternativa:

```bash
cmake -B build -DUSE_SYSTEM_HELPERS=ON              # samples/Common dell'installazione CUDA (se presente)
cmake -B build -DCUDA_HELPERS_DIR=/percorso/Common  # directory indicata esplicitamente
```

## Esecuzione

Gli eseguibili si trovano in `build/<directory>/`, ad esempio:

```bash
./build/introduction/deviceQuery
./build/matvec/matrix_vector_2d_block 1024 1024
./build/reduction/reduction_v3 1048576 256
```
## Consigli utili
Il numero di blocchi dovrebbe essere un multiplo del numero dei Streaming Multiprocessor.
Il numero di thread in un blocco dovrebbe essere un multiplo di 32.