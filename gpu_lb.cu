// Modul GPU (CUDA): wsadowe liczenie LB2 dla paczki wezlow - jeden watek CUDA = jeden wezel.
// CPU (main.cpp) zarzadza drzewem i liczy LB1; na GPU trafiaja tylko wezly nieodciete przez LB1.
// Kazdy watek CPU ma wlasny kontekst (pamiec + kolejka CUDA), wiec w wersji hybrydowej watki
// wysylaja paczki niezaleznie od siebie.
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include "gpu_lb.h"
#include "lb2_core.h"

#define CUDA_CHECK(call) do { \
    cudaError_t err_ = (call); \
    if (err_ != cudaSuccess) { \
        fprintf(stderr, "Blad CUDA (%s:%d): %s\n", __FILE__, __LINE__, cudaGetErrorString(err_)); \
        exit(1); \
    } \
} while (0)

// dane instancji na GPU (kopiowane raz, tylko do odczytu - wspolne dla wszystkich watkow)
static int g_N = 0, g_M = 0, g_K = 0;
static int *d_pm1 = nullptr, *d_pm2 = nullptr, *d_JO = nullptr, *d_JA = nullptr, *d_JB = nullptr, *d_JL = nullptr;
static char g_name[256] = "?";

// pamiec paczki jednego watku CPU
struct GpuCtx {
    int max_batch;
    cudaStream_t stream;
    int *d_ft, *d_tmin, *d_lb1, *d_out;
    unsigned long long *d_mask;
};

__global__ void lb2_kernel(int count, int N, int M, int K,
                           const int *__restrict__ pm1, const int *__restrict__ pm2,
                           const int *__restrict__ JO, const int *__restrict__ JA,
                           const int *__restrict__ JB, const int *__restrict__ JL,
                           const int *__restrict__ ft, const int *__restrict__ tmin,
                           const unsigned long long *__restrict__ mask, const int *__restrict__ lb1,
                           int up, int *__restrict__ out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = lb2_one(i, N, M, K, pm1, pm2, JO, JA, JB, JL, ft, tmin, mask, lb1, up);
}

bool gpu_init(int N, int M, int K, const int *pair_m1, const int *pair_m2,
              const int *JO, const int *JA, const int *JB, const int *JL) {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) return false;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    snprintf(g_name, sizeof g_name, "%s", prop.name);

    g_N = N; g_M = M; g_K = K;
    size_t kn = (size_t)K * N * sizeof(int);
    if (kn == 0) kn = sizeof(int);          // cudaMalloc(0) - na wszelki wypadek co najmniej 1 element
    size_t k1 = (size_t)(K > 0 ? K : 1) * sizeof(int);
    CUDA_CHECK(cudaMalloc(&d_pm1, k1));
    CUDA_CHECK(cudaMalloc(&d_pm2, k1));
    CUDA_CHECK(cudaMalloc(&d_JO, kn));
    CUDA_CHECK(cudaMalloc(&d_JA, kn));
    CUDA_CHECK(cudaMalloc(&d_JB, kn));
    CUDA_CHECK(cudaMalloc(&d_JL, kn));
    if (K > 0) {
        size_t n = (size_t)K * N * sizeof(int);
        CUDA_CHECK(cudaMemcpy(d_pm1, pair_m1, K * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_pm2, pair_m2, K * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_JO, JO, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_JA, JA, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_JB, JB, n, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_JL, JL, n, cudaMemcpyHostToDevice));
    }
    return true;
}

GpuCtx *gpu_ctx_create(int max_batch) {
    GpuCtx *c = new GpuCtx;
    c->max_batch = max_batch;
    CUDA_CHECK(cudaStreamCreate(&c->stream));
    CUDA_CHECK(cudaMalloc(&c->d_ft, (size_t)max_batch * g_M * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_tmin, (size_t)max_batch * g_M * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_mask, (size_t)max_batch * sizeof(unsigned long long)));
    CUDA_CHECK(cudaMalloc(&c->d_lb1, (size_t)max_batch * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&c->d_out, (size_t)max_batch * sizeof(int)));
    return c;
}

void gpu_ctx_free(GpuCtx *c) {
    if (!c) return;
    cudaFree(c->d_ft); cudaFree(c->d_tmin); cudaFree(c->d_mask); cudaFree(c->d_lb1); cudaFree(c->d_out);
    cudaStreamDestroy(c->stream);
    delete c;
}

void gpu_lb2(GpuCtx *c, int count, const int *ft, const int *tmin, const unsigned long long *mask,
             const int *lb1, int up, int *out_lb) {
    if (count <= 0) return;
    if (count > c->max_batch) { fprintf(stderr, "gpu_lb2: paczka wieksza niz przygotowana pamiec\n"); exit(1); }

    // kopie i jadro w kolejce tego watku - inne watki uzywaja swoich kolejek
    CUDA_CHECK(cudaMemcpyAsync(c->d_ft, ft, (size_t)count * g_M * sizeof(int), cudaMemcpyHostToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_tmin, tmin, (size_t)count * g_M * sizeof(int), cudaMemcpyHostToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_mask, mask, (size_t)count * sizeof(unsigned long long), cudaMemcpyHostToDevice, c->stream));
    CUDA_CHECK(cudaMemcpyAsync(c->d_lb1, lb1, (size_t)count * sizeof(int), cudaMemcpyHostToDevice, c->stream));

    const int threads = 128;
    const int blocks = (count + threads - 1) / threads;
    lb2_kernel<<<blocks, threads, 0, c->stream>>>(count, g_N, g_M, g_K, d_pm1, d_pm2, d_JO, d_JA, d_JB, d_JL,
                                                  c->d_ft, c->d_tmin, c->d_mask, c->d_lb1, up, c->d_out);
    CUDA_CHECK(cudaGetLastError());

    CUDA_CHECK(cudaMemcpyAsync(out_lb, c->d_out, (size_t)count * sizeof(int), cudaMemcpyDeviceToHost, c->stream));
    CUDA_CHECK(cudaStreamSynchronize(c->stream));   // czekamy tylko na wlasna kolejke
}

void gpu_free() {
    cudaFree(d_pm1); cudaFree(d_pm2); cudaFree(d_JO); cudaFree(d_JA); cudaFree(d_JB); cudaFree(d_JL);
    d_pm1 = d_pm2 = d_JO = d_JA = d_JB = d_JL = nullptr;
}

void gpu_warmup() {
    cudaFree(0);   // pierwsze wywolanie CUDA tworzy kontekst (zwykle 0,2-0,5 s)
}

const char *gpu_name() { return g_name; }
