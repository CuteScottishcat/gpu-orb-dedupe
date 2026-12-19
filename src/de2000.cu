#include "de2000.cuh"

#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

#ifndef M_PI
#define M_PI 3.14159265358979323846f
#endif

namespace {

constexpr int DE_BINS = 1024;
constexpr float DE_BIN_WIDTH = 0.25f;
constexpr int THREADS = 256;
constexpr int MAX_BLOCKS = 256;

__host__ __device__ inline float lin_srgb(float c) {
    c /= 255.0f;
    return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f);
}

__host__ __device__ inline float lab_f(float t) {
    return t > 0.008856f ? cbrtf(t) : (7.787f * t + 16.0f / 116.0f);
}

__host__ __device__ inline void bgr_to_lab(unsigned char b8, unsigned char g8, unsigned char r8,
                                           float& L, float& A, float& B) {
    const float R = lin_srgb((float)r8);
    const float G = lin_srgb((float)g8);
    const float Bl = lin_srgb((float)b8);
    const float X = 0.4124564f * R + 0.3575761f * G + 0.1804375f * Bl;
    const float Y = 0.2126729f * R + 0.7151522f * G + 0.0721750f * Bl;
    const float Z = 0.0193339f * R + 0.1191920f * G + 0.9503041f * Bl;
    const float fx = lab_f(X / 0.95047f);
    const float fy = lab_f(Y);
    const float fz = lab_f(Z / 1.08883f);
    L = 116.0f * fy - 16.0f;
    A = 500.0f * (fx - fy);
    B = 200.0f * (fy - fz);
}

__host__ __device__ inline float ciede2000(float L1, float a1, float b1,
                                           float L2, float a2, float b2) {
    const float D = (float)M_PI / 180.0f;
    const float C1 = sqrtf(a1 * a1 + b1 * b1);
    const float C2 = sqrtf(a2 * a2 + b2 * b2);
    const float Cbar = (C1 + C2) * 0.5f;
    const float Cbar7 = powf(Cbar, 7.0f);
    const float G = 0.5f * (1.0f - sqrtf(Cbar7 / (Cbar7 + 6103515625.0f)));
    const float a1p = (1.0f + G) * a1;
    const float a2p = (1.0f + G) * a2;
    const float C1p = sqrtf(a1p * a1p + b1 * b1);
    const float C2p = sqrtf(a2p * a2p + b2 * b2);
    float h1p = atan2f(b1, a1p);
    if (h1p < 0) h1p += 2.0f * (float)M_PI;
    float h2p = atan2f(b2, a2p);
    if (h2p < 0) h2p += 2.0f * (float)M_PI;
    if (C1p == 0) h1p = 0;
    if (C2p == 0) h2p = 0;

    const float dLp = L2 - L1;
    const float dCp = C2p - C1p;
    float dhp = 0.0f;
    const float hdiff = h2p - h1p;
    if (C1p * C2p != 0) {
        if (fabsf(hdiff) <= (float)M_PI) dhp = hdiff;
        else if (hdiff > (float)M_PI) dhp = hdiff - 2.0f * (float)M_PI;
        else dhp = hdiff + 2.0f * (float)M_PI;
    }
    const float dHp = 2.0f * sqrtf(C1p * C2p) * sinf(dhp * 0.5f);
    const float Lbar = (L1 + L2) * 0.5f;
    const float Cbarp = (C1p + C2p) * 0.5f;

    float hbar;
    const float hsum = h1p + h2p;
    if (C1p * C2p == 0) hbar = hsum;
    else if (fabsf(h1p - h2p) <= (float)M_PI) hbar = hsum * 0.5f;
    else if (hsum < 2.0f * (float)M_PI) hbar = (hsum + 2.0f * (float)M_PI) * 0.5f;
    else hbar = (hsum - 2.0f * (float)M_PI) * 0.5f;

    const float T = 1.0f
        - 0.17f * cosf(hbar - 30.0f * D)
        + 0.24f * cosf(2.0f * hbar)
        + 0.32f * cosf(3.0f * hbar + 6.0f * D)
        - 0.20f * cosf(4.0f * hbar - 63.0f * D);
    const float dtheta = 30.0f * expf(-powf((hbar - 275.0f * D) / (25.0f * D), 2.0f));
    const float Cbarp7 = powf(Cbarp, 7.0f);
    const float RC = 2.0f * sqrtf(Cbarp7 / (Cbarp7 + 6103515625.0f));
    const float Lm = Lbar - 50.0f;
    const float SL = 1.0f + 0.015f * Lm * Lm / sqrtf(20.0f + Lm * Lm);
    const float SC = 1.0f + 0.045f * Cbarp;
    const float SH = 1.0f + 0.015f * Cbarp * T;
    const float RT = -sinf(2.0f * dtheta) * RC;
    const float x = dLp / SL;
    const float y = dCp / SC;
    const float z = dHp / SH;
    return sqrtf(x * x + y * y + z * z + RT * y * z);
}

__global__ void de2000_kernel(const unsigned char* a,
                              const unsigned char* b,
                              const unsigned char* mask,
                              int n,
                              float* gsum,
                              unsigned int* gcount,
                              unsigned int* ghist) {
    __shared__ unsigned int shist[DE_BINS];
    __shared__ float red[THREADS];
    __shared__ unsigned int redc[THREADS];

    const int tid = threadIdx.x;
    for (int i = tid; i < DE_BINS; i += blockDim.x) shist[i] = 0;
    __syncthreads();

    float local_sum = 0.0f;
    unsigned int local_count = 0;
    for (int idx = blockIdx.x * blockDim.x + tid; idx < n; idx += blockDim.x * gridDim.x) {
        if (mask && !mask[idx]) continue;
        const int off = idx * 3;
        float L1, A1, B1, L2, A2, B2;
        bgr_to_lab(a[off + 0], a[off + 1], a[off + 2], L1, A1, B1);
        bgr_to_lab(b[off + 0], b[off + 1], b[off + 2], L2, A2, B2);
        const float de = ciede2000(L1, A1, B1, L2, A2, B2);
        local_sum += de;
        ++local_count;
        int bin = (int)(de / DE_BIN_WIDTH);
        if (bin < 0) bin = 0;
        if (bin >= DE_BINS) bin = DE_BINS - 1;
        atomicAdd(&shist[bin], 1u);
    }

    red[tid] = local_sum;
    redc[tid] = local_count;
    __syncthreads();
    for (int s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            red[tid] += red[tid + s];
            redc[tid] += redc[tid + s];
        }
        __syncthreads();
    }
    if (tid == 0) {
        if (red[0] != 0.0f) atomicAdd(gsum, red[0]);
        if (redc[0]) atomicAdd(gcount, redc[0]);
    }
    for (int i = tid; i < DE_BINS; i += blockDim.x) {
        const unsigned int v = shist[i];
        if (v) atomicAdd(&ghist[i], v);
    }
}

inline void set_err(char* err, int err_len, const char* msg) {
    if (err && err_len > 0) {
        std::snprintf(err, (size_t)err_len, "%s", msg);
    }
}

}  // namespace

int gpu_de2000_stats(const unsigned char* a_bgr,
                     const unsigned char* b_bgr,
                     const unsigned char* mask,
                     int width,
                     int height,
                     GpuDe2000Stats* out,
                     char* err,
                     int err_len) {
    if (!a_bgr || !b_bgr || !out || width <= 0 || height <= 0) {
        set_err(err, err_len, "invalid image/arguments");
        return 1;
    }
    const long long nll = (long long)width * (long long)height;
    if (nll > (long long)std::numeric_limits<int>::max()) {
        set_err(err, err_len, "image too large for 32-bit pixel index");
        return 1;
    }
    const int n = (int)nll;
    const size_t rgb_bytes = (size_t)n * 3u;
    const size_t mask_bytes = (size_t)n;

    unsigned char* da = nullptr;
    unsigned char* db = nullptr;
    unsigned char* dm = nullptr;
    float* dsum = nullptr;
    unsigned int* dcount = nullptr;
    unsigned int* dhist = nullptr;

    auto cleanup = [&]() {
        if (da) cudaFree(da);
        if (db) cudaFree(db);
        if (dm) cudaFree(dm);
        if (dsum) cudaFree(dsum);
        if (dcount) cudaFree(dcount);
        if (dhist) cudaFree(dhist);
    };
    auto fail = [&](const char* msg) {
        set_err(err, err_len, msg);
        cleanup();
        return 1;
    };

    if (cudaMalloc((void**)&da, rgb_bytes) != cudaSuccess) return fail("cudaMalloc a failed");
    if (cudaMalloc((void**)&db, rgb_bytes) != cudaSuccess) return fail("cudaMalloc b failed");
    if (mask && cudaMalloc((void**)&dm, mask_bytes) != cudaSuccess) return fail("cudaMalloc mask failed");
    if (cudaMalloc((void**)&dsum, sizeof(float)) != cudaSuccess) return fail("cudaMalloc sum failed");
    if (cudaMalloc((void**)&dcount, sizeof(unsigned int)) != cudaSuccess) return fail("cudaMalloc count failed");
    if (cudaMalloc((void**)&dhist, DE_BINS * sizeof(unsigned int)) != cudaSuccess) return fail("cudaMalloc hist failed");

    if (cudaMemcpy(da, a_bgr, rgb_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return fail("cudaMemcpy a failed");
    if (cudaMemcpy(db, b_bgr, rgb_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return fail("cudaMemcpy b failed");
    if (mask && cudaMemcpy(dm, mask, mask_bytes, cudaMemcpyHostToDevice) != cudaSuccess) return fail("cudaMemcpy mask failed");
    if (cudaMemset(dsum, 0, sizeof(float)) != cudaSuccess) return fail("cudaMemset sum failed");
    if (cudaMemset(dcount, 0, sizeof(unsigned int)) != cudaSuccess) return fail("cudaMemset count failed");
    if (cudaMemset(dhist, 0, DE_BINS * sizeof(unsigned int)) != cudaSuccess) return fail("cudaMemset hist failed");

    const int blocks = std::max(1, std::min(MAX_BLOCKS, (n + THREADS - 1) / THREADS));
    de2000_kernel<<<blocks, THREADS>>>(da, db, mask ? dm : nullptr, n, dsum, dcount, dhist);
    if (cudaGetLastError() != cudaSuccess) return fail("de2000 kernel launch failed");
    if (cudaDeviceSynchronize() != cudaSuccess) return fail("de2000 kernel execution failed");

    float total_sum = 0.0f;
    unsigned int total_count = 0;
    unsigned int hist[DE_BINS];
    if (cudaMemcpy(&total_sum, dsum, sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("cudaMemcpy sum failed");
    if (cudaMemcpy(&total_count, dcount, sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("cudaMemcpy count failed");
    if (cudaMemcpy(hist, dhist, DE_BINS * sizeof(unsigned int), cudaMemcpyDeviceToHost) != cudaSuccess) return fail("cudaMemcpy hist failed");

    if (total_count == 0) {
        cleanup();
        set_err(err, err_len, "no valid pixels to compare");
        return 1;
    }

    const unsigned long long target = (unsigned long long)std::ceil((double)total_count * 0.90);
    unsigned long long acc = 0;
    int p90_bin = 0;
    for (int i = 0; i < DE_BINS; ++i) {
        acc += hist[i];
        if (acc >= target) {
            p90_bin = i;
            break;
        }
    }
    out->mean = total_sum / (float)total_count;
    out->p90 = ((float)p90_bin + 0.5f) * DE_BIN_WIDTH;
    out->pixels = total_count;
    cleanup();
    return 0;
}
