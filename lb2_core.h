// LB2 dla jednego wezla - kod wspolny dla jadra CUDA (gpu_lb.cu) i testow na CPU.
// Ten sam algorytm co LB2 w main.cpp (lb_child): dwumaszynowa relaksacja z opoznieniami dla kazdej pary maszyn,
// zadania w kolejnosci Johnsona-Mittena, pomijane sa zadania juz zaplanowane (bit w masce = 0).
#pragma once

#ifdef __CUDACC__
#define LB2_FN __device__ __forceinline__
#else
#define LB2_FN inline
#endif

LB2_FN int lb2_one(int i, int N, int M, int K,
                   const int *pair_m1, const int *pair_m2,
                   const int *JO, const int *JA, const int *JB, const int *JL,
                   const int *ft, const int *tmin, const unsigned long long *mask, const int *lb1, int up) {
    const int *f = ft + i * M;
    const int *tm = tmin + i * M;
    const unsigned long long msk = mask[i];
    int lb = lb1[i];

    for (int k = 0; k < K && lb < up; k++) {
        const int m2 = pair_m2[k];
        int t1 = f[pair_m1[k]];
        int t2 = f[m2];
        for (int c = 0; c < N; c++) {
            const int j = JO[k * N + c];
            if ((msk >> j) & 1ULL) {
                t1 += JA[k * N + c];
                int start = t1 + JL[k * N + c];
                if (start < t2) start = t2;
                t2 = start + JB[k * N + c];
            }
        }
        int v = t2 + tm[m2];
        if (v > lb) lb = v;
    }
    return lb;
}
