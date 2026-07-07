#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <cuda_runtime.h>
#include <device_launch_parameters.h>

#define N 1024  // Matrices NxN

#define CUDA_CHECK(call) do {                                      \
    cudaError_t _e = (call);                                       \
    if (_e != cudaSuccess) {                                       \
        fprintf(stderr, "CUDA error %s:%d: %s\n",                  \
                __FILE__, __LINE__, cudaGetErrorString(_e));       \
        exit(EXIT_FAILURE);                                        \
    }                                                              \
} while (0)

// Kernel GPU: cada hilo calcula un elemento de la matriz C
__global__ void matrixMultiplyGPU(const float *A, const float *B, float *C, int n) {
    int row = blockIdx.y * blockDim.y + threadIdx.y; // y -> filas
    int col = blockIdx.x * blockDim.x + threadIdx.x; // x -> columnas
    if (row >= n || col >= n) return;

    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += A[row * n + i] * B[i * n + col];
    }
    C[row * n + col] = sum;
}

// Version CPU: multiplicacion secuencial con tres lazos anidados (modelo Von Neumann)
void matrixMultiplyCPU(const float *A, const float *B, float *C, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            float sum = 0.0f;
            for (int k = 0; k < n; k++) {
                sum += A[i * n + k] * B[k * n + j]; // producto punto fila i x columna j
            }
            C[i * n + j] = sum;
        }
    }
}

void initializeMatrix(float *matrix, int elements) {
    for (int i = 0; i < elements; i++) {
        matrix[i] = (float)(rand() % 100);
    }
}

void printMatrix(const float *matrix, int n) {
    for (int i = 0; i < n; i++) {
        for (int j = 0; j < n; j++) {
            printf("%.2f ", matrix[i * n + j]);
        }
        printf("\n");
    }
}

int main() {
    srand(1234);

    const size_t bytes = (size_t)N * (size_t)N * sizeof(float);

    // Host
    float *h_A    = (float*)malloc(bytes);
    float *h_B    = (float*)malloc(bytes);
    float *h_C    = (float*)malloc(bytes); // resultado GPU
    float *h_C_cpu = (float*)malloc(bytes); // resultado CPU
    if (!h_A || !h_B || !h_C || !h_C_cpu) {
        fprintf(stderr, "No se pudo asignar memoria en host.\n");
        return EXIT_FAILURE;
    }

    initializeMatrix(h_A, N * N);
    initializeMatrix(h_B, N * N);

    // Ejecucion CPU y medicion de tiempo
    printf("Ejecutando multiplicacion en CPU:\n");
    clock_t t0 = clock();
    matrixMultiplyCPU(h_A, h_B, h_C_cpu, N);
    clock_t t1 = clock();
    double timeCPU = (double)(t1 - t0) / CLOCKS_PER_SEC * 1000.0;
    printf("Tiempo CPU: %.2f ms\n\n", timeCPU);

    // Device
    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr;
    CUDA_CHECK(cudaMalloc((void**)&d_A, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_B, bytes));
    CUDA_CHECK(cudaMalloc((void**)&d_C, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B, bytes, cudaMemcpyHostToDevice));

    // Configuracion de ejecucion
    dim3 threadsPerBlock(16, 16);
    dim3 blocksPerGrid((N + threadsPerBlock.x - 1) / threadsPerBlock.x,
                       (N + threadsPerBlock.y - 1) / threadsPerBlock.y);

    // Medicion de tiempo GPU con cudaEvent (precision de microsegundos)
    cudaEvent_t evStart, evStop;
    CUDA_CHECK(cudaEventCreate(&evStart));
    CUDA_CHECK(cudaEventCreate(&evStop));

    // Lanzamiento del kernel
    printf("Ejecutando multiplicacion en GPU:\n");
    CUDA_CHECK(cudaEventRecord(evStart));
    matrixMultiplyGPU<<<blocksPerGrid, threadsPerBlock>>>(d_A, d_B, d_C, N);
    CUDA_CHECK(cudaEventRecord(evStop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize()); // esperar a que la GPU termine

    float timeGPU = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&timeGPU, evStart, evStop));
    printf("Tiempo GPU: %.2f ms\n\n", timeGPU);

    // Copiar resultado de vuelta
    CUDA_CHECK(cudaMemcpy(h_C, d_C, bytes, cudaMemcpyDeviceToHost));

    // Resumen comparativo

    printf("RESUMEN COMPARATIVO\n");
    printf("-----------------------------------------------\n");
    printf("CPU secuencial: %10.2f ms\n", timeCPU);
    printf("GPU paralela: %10.2f ms  (speedup x%.1f)\n",
           timeGPU, timeCPU / timeGPU);
    printf("----------------------------------------------\n");

    // (Opcional) imprimir un subbloque pequeno para verificar
    printf("Subbloque resultado GPU (primeros 8x8):\n");
    printMatrix(h_C, 8);

    // Liberar
    CUDA_CHECK(cudaEventDestroy(evStart));
    CUDA_CHECK(cudaEventDestroy(evStop));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    free(h_A);
    free(h_B);
    free(h_C);
    free(h_C_cpu);

    printf("Multiplicacion completada correctamente.\n");
    return 0;
}
