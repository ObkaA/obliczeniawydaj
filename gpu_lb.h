// Interfejs modulu GPU: wsadowe liczenie LB2 (punkty 4 i 7 sprawozdania).
// Implementacja CUDA: gpu_lb.cu. Program glowny (main.cpp) uzywa go tylko przy kompilacji z -DUSE_CUDA.
#pragma once

/**
 * Wspolne dane instancji, kopiowane na GPU raz, przed przeszukiwaniem.
 * K - liczba par maszyn; dla pary k: maszyny pair_m1[k] < pair_m2[k], zadania w kolejnosci Johnsona
 * z opoznieniami JO[k*N + i] oraz czasy na m1 (JA), na m2 (JB) i opoznienie (JL) w tej samej kolejnosci.
 * Zwraca false, gdy nie ma karty CUDA.
 */
bool gpu_init(int N, int M, int K, const int *pair_m1, const int *pair_m2,
              const int *JO, const int *JA, const int *JB, const int *JL);

/**
 * Kontekst jednego watku CPU: wlasna pamiec na paczke i wlasna kolejka CUDA (stream), wiec kilka watkow
 * moze wysylac paczki na GPU jednoczesnie, bez czekania na siebie. max_batch - najwieksza paczka.
 */
struct GpuCtx;
GpuCtx *gpu_ctx_create(int max_batch);
void gpu_ctx_free(GpuCtx *ctx);

/**
 * LB2 dla paczki 'count' wezlow (tablice wezel po wezle, M liczb na wezel):
 *   ft[i*M + m]   - czasy zakonczenia wezla i na maszynach,
 *   tmin[i*M + m] - najmniejszy ogon niezaplanowanych zadan na maszynie m,
 *   mask[i]       - bit j = 1, gdy zadanie j nie jest jeszcze zaplanowane (N <= 64),
 *   lb1[i]        - oszacowanie z CPU (LB1), od ktorego zaczyna sie LB2.
 * Wynik: out_lb[i] = max(lb1, LB2). Liczenie dla wezla konczy sie wczesniej, gdy osiagnie up.
 * Funkcja czeka na wynik (tylko na wlasna kolejke CUDA).
 */
void gpu_lb2(GpuCtx *ctx, int count, const int *ft, const int *tmin, const unsigned long long *mask,
             const int *lb1, int up, int *out_lb);

void gpu_free();

// Uruchomienie CUDA (kontekst sterownika) przed pomiarem czasu - zeby czas obejmowal tylko algorytm.
void gpu_warmup();

const char *gpu_name();   // nazwa karty (do wypisania w wynikach)
