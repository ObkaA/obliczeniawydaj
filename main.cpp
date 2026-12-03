#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <climits>
#include <chrono>
#include <numeric>
#include <atomic>
#include <deque>
#include <thread>
#include <cstdlib>
#include <set>
#include <omp.h>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef USE_CUDA
#include "gpu_lb.h"
#endif

/*
 * Uzycie:
 *   bb.exe <plik_instancji> <algorytm> [watki] [opcje]
 *
 * Algorytmy:
 *   qneh       - sama heurystyka QNEH
 *   seq        - sekwencyjny B&B (DFS)
 *   omp        - OpenMP, podzial na podproblemy + schedule(dynamic) (punkt odniesienia dla ws)
 *   ws         - work stealing: prywatne kolejki watkow, kradziez z gornych poziomow drzewa
 *   mpi        - MPI: koordynator (proces 0) + wykonawcy liczacy paczki podproblemow algorytmem ws
 *                (wymaga kompilacji z /DUSE_MPI i uruchomienia przez mpiexec; 'watki' = watki na wykonawce)
 *   gpu        - CPU prowadzi DFS i liczy LB1, GPU liczy LB2 paczkami (kompilacja nvcc z -DUSE_CUDA i gpu_lb.cu)
 *   hybrid     - work stealing jak ws, a kazdy watek wysyla swoje paczki LB2 na GPU (punkt 7 sprawozdania)
 *
 * Opcje:
 *   --depth D        glebokosc poczatkowego podzialu drzewa dla omp i ws
 *                    (domyslnie dobierana automatycznie: co najmniej 2000 podproblemow na watek)
 *   --lb 1|2|12      oszacowanie dolne: tylko LB1, tylko LB2, dwuetapowe LB1 -> LB2 (domyslnie 12)
 *   --batch P        gpu/hybrid: ile dzieci zbierac do jednej paczki dla GPU (domyslnie 4096)
 *   --ub U           startowe UB: szukane sa tylko rozwiazania z Cmax <= U (np. U = znane optimum,
 *                    wtedy algorytm prawie nie szuka, tylko dowodzi optymalnosci)
 *   --csv PLIK       dopisz wiersz z wynikiem do pliku CSV (naglowek dodawany do pustego pliku)
 *   --ub-log PLIK    zapisz UB i globalne LB w czasie do pliku CSV - do wykresu zbieznosci
 *   --gantt PLIK     zapisz harmonogram najlepszego rozwiazania (maszyna, zadanie, start, koniec) - wykres Gantta
 *   --profile PLIK   zapisz przedzialy pracy watkow / procesow MPI - wykres obciazenia
 *   --verbose        wypisuj kazda poprawe UB na ekran (poza pomiarem czasu nie ma to wplywu na wynik,
 *                    ale samo wypisywanie wydluza obliczenia - do pomiarow nie uzywac)
 *
 * Przyklady:
 *   bb.exe dane\tai20_10_0 seq
 *   bb.exe dane\tai20_10_0 ws 8 --csv wyniki.csv
 *   bb.exe dane\tai20_10_0 ws 4 --depth 4 --ub-log ub_ws4.csv
 *   mpiexec -n 5 bb.exe dane\tai20_10_0 mpi 4      (1 koordynator + 4 wykonawcow po 4 watki)
 *
 * Definicja odwiedzonego wezla (wspolna dla wszystkich wariantow): wezel, ktory zostal rozwiniety
 * (policzono oszacowania jego dzieci) albo kompletny liscie (pelna permutacja). Wezly odciete przez
 * LB nie sa liczone.
 */

/*PROCESS***************************************************************************************************/

/**
 * Struktura do przedstawienia pojedynczego zadania
 */
struct Process
{
    std::vector <int> p;
    Process(){};
};

/*ELEM_OF_GRAPH**********************************************************************************************/

struct Elem_of_qneh_graph{
    int duration=0;
    int end_time=0;
    int inverse_end_time=0;
    Elem_of_qneh_graph(){}
    Elem_of_qneh_graph(int d, int et, int iet){duration=d; end_time=et; inverse_end_time=iet;}
};

/*WEZLY I KOLEJKI*******************************************************************************************/

struct Child_node {
    int job;
    int lb;
};

struct BBNode {
    std::vector<int> used;   // poczatek permutacji - reszta (czasy) jest liczona po zdjeciu z kolejki
    int lb = 0;              // oszacowanie (do sledzenia LB w czasie)
};

struct WorkDeque {
    std::deque<BBNode> q;
    omp_lock_t lock;

    WorkDeque() { omp_init_lock(&lock); }
    ~WorkDeque() { omp_destroy_lock(&lock); }
    WorkDeque(const WorkDeque&) = delete;
    WorkDeque& operator=(const WorkDeque&) = delete;
};

struct UBRecord {
    double time_ms;
    int value;
    int thread;
};

struct ProfileRecord {        // przedzial pracy watku / procesu MPI (do wykresu obciazenia)
    int worker;
    double start_ms, end_ms;
};

/*PROBLEM****************************************************************************************************/

/**
 * Klasa do przechowywania danych o wszystkich zadaniach na wszystkich maszynach
 */
class Problem
{
protected:
    int N = 0;
    int M = 0;
    int seed = 0;
    int UB_lit = 0;
    int LB_lit = 0;
    std::vector<Process> times;
    std::vector<int> sequence;
    std::vector<std::vector<int>> tails;
    std::atomic<int> Cmax{INT_MAX};

    bool odczytanie_pliku(const std::string &name);
    int calculate_Cmax(const std::vector <int> &seq) const;
public:
    bool loaded = false;
    Problem(const std::string &data_file);
    void print_times() const;
    void print_sequence() const;
    void print_Cmax() const;
    int get_Cmax() const { return Cmax.load(); }
    int get_UB_lit() const { return UB_lit; }
    int get_LB_lit() const { return LB_lit; }
    int get_N() const { return N; }
    int get_M() const { return M; }
    bool check_sequence() const;   // czy sequence to permutacja i czy jej Cmax == zapamietany Cmax
    bool write_gantt(const std::string &file) const;   // harmonogram najlepszego rozwiazania (CSV)
};

/**
 * Inicjalizacja klasy na podstawie pliku wejsciowego
 * data_file - plik wejsciowy
 */
Problem::Problem(const std::string &data_file)
{
    loaded = odczytanie_pliku(data_file);
    if (!loaded) return;
    Cmax.store(calculate_Cmax(sequence));

    // ogony: suma czasow zadania na maszynach za maszyna m
    tails.assign(N, std::vector<int>(M, 0));
    for (int i = 0; i < N; i++) {
        for (int m = M - 2; m >= 0; m--) {
            tails[i][m] = tails[i][m + 1] + times[i].p[m + 1];
        }
    }
}

/**
 * Pobieranie danych z pliku (format Taillarda)
 * name - nazwa pliku
 */
bool Problem::odczytanie_pliku(const std::string &name){
    std::ifstream FILE(name);
    if (!FILE) return false;
    std::string line;

    // pomijamy pierwszy wiersz
    std::getline(FILE, line);
    FILE >> N >> M >> seed >> UB_lit >> LB_lit;

    // czyscimy reszte drugiego wiersza i trzeci wiersz
    std::getline(FILE, line);
    std::getline(FILE, line);

    if (!FILE || N <= 0 || M <= 0) return false;

    times.resize(N);
    sequence.resize(N);
    for(int i = 0; i < N; i++) {
        times[i].p.resize(M);
        sequence[i] = i;
    }

    for(int m = 0; m < M; m++) {
        for(int j = 0; j < N; j++) {
            FILE >> times[j].p[m];
        }
    }
    return (bool)FILE;
}

/**
 * Liczenie Cmax dla podanej kolejnosci
 */
int Problem::calculate_Cmax(const std::vector <int> &seq) const {
    std::vector<int> finish_time(M,0);

    for(int job : seq){
        finish_time[0]+=times[job].p[0];
        for(int m=1; m<M; m++){
            finish_time[m]= std::max(finish_time[m-1],finish_time[m])+times[job].p[m];
        }
    }
    return finish_time[M-1];
}

bool Problem::check_sequence() const {
    if ((int)sequence.size() != N) return false;
    std::vector<bool> seen(N, false);
    for (int j : sequence) {
        if (j < 0 || j >= N || seen[j]) return false;
        seen[j] = true;
    }
    return calculate_Cmax(sequence) == Cmax.load();
}

/**
 * Harmonogram dla sekwencji: dla kazdej maszyny i zadania czas rozpoczecia i zakonczenia - do wykresu Gantta.
 */
bool Problem::write_gantt(const std::string &file) const {
    std::ofstream out(file);
    if (!out) return false;
    out << "maszyna,zadanie,pozycja,start,koniec\n";
    std::vector<int> finish(M, 0);
    for (int pos = 0; pos < (int)sequence.size(); pos++) {
        int job = sequence[pos];
        for (int m = 0; m < M; m++) {
            int start = std::max(finish[m], m > 0 ? finish[m - 1] : 0);
            finish[m] = start + times[job].p[m];
            out << m << "," << job << "," << pos << "," << start << "," << finish[m] << "\n";
        }
    }
    return true;
}

void Problem::print_times() const{
    for(int i=0; i<N; i++){
        for(int j=0; j<M; j++){
            std::cout << times[sequence[i]].p[j] << " ";
        }
        std::cout<<"\n";
    }
}

void Problem::print_sequence() const{
    std::cout<< "Sekwencja: ";
    for(int i=0; i<N; i++){
        std::cout<< sequence[i] << " ";
    }
    std::cout<<"\n";
}

void Problem::print_Cmax() const{
    std::cout<< "Cmax: " << Cmax.load() << "\n";
}

/*SOLVER*****************************************************************************************************/

/**
 * Dane pomocnicze do LB1, liczone raz dla wezla-rodzica (a nie osobno dla kazdego dziecka):
 *   R[m]    - suma czasow niezaplanowanych zadan na maszynie m
 *   min1[m] - najmniejszy ogon (tail) wsrod niezaplanowanych zadan na maszynie m, arg1[m] - jego zadanie
 *   min2[m] - drugi najmniejszy ogon (potrzebny, gdy dziecko zabiera zadanie arg1[m])
 * Dzieki temu LB1 dziecka kosztuje O(M) zamiast O(N*M). Wartosc jest identyczna jak przy liczeniu od zera.
 */
struct LBStats {
    std::vector<int> R, min1, min2, arg1;
    // LB2: dla kazdej pary maszyn niezaplanowane zadania rodzica w kolejnosci Johnsona (budowane leniwie,
    // dopiero gdy ktores dziecko potrzebuje LB2). Dziecko pomija w nich tylko swoje zadanie.
    bool compact_ready = false;
    int cnt = 0;
    std::vector<int> cj, ca, cb, cl;   // [k*N + i]: zadanie, czas na m1, czas na m2, opoznienie
};

/**
 * Prywatne bufory watku. Zakladane raz, wiec w petli B&B nie ma alokacji pamieci.
 *   ft[d]       - czasy zakonczenia na maszynach dla wezla na glebokosci d
 *   children[d] - dzieci wezla na glebokosci d (posortowane po LB)
 */
struct Workspace {
    std::vector<std::vector<int>> ft;
    std::vector<std::vector<Child_node>> children;
    std::vector<char> is_used;
    std::vector<int> used;
    std::vector<int> tmp_ft;
    std::vector<int> tmin;
    LBStats st;

    // tylko dla ws: ktore dziecko jest przetwarzane na kazdym poziomie (do oddawania pracy)
    std::vector<int> pos;
    int base_depth = 0;     // glebokosc, od ktorej zaczyna sie biezaca praca watku
    int tid = 0;
    bool share = false;     // czy oddawac prace bezczynnym watkom

    void init(int N, int M) {
        ft.assign(N + 1, std::vector<int>(M, 0));
        children.assign(N + 1, std::vector<Child_node>());
        for (auto &c : children) c.reserve(N);
        is_used.assign(N, 0);
        used.assign(N, -1);
        tmp_ft.assign(M, 0);
        tmin.assign(M, 0);
        pos.assign(N + 1, 0);
        st.R.assign(M, 0); st.min1.assign(M, 0); st.min2.assign(M, 0); st.arg1.assign(M, -1);
        int K = M * (M - 1) / 2;
        st.cj.assign(K * N, 0); st.ca.assign(K * N, 0); st.cb.assign(K * N, 0); st.cl.assign(K * N, 0);
    }
};

#ifdef USE_CUDA
/**
 * Bufory paczki jednego watku (po stronie CPU) i jego kontekst GPU.
 */
struct GpuBatch {
    std::vector<int> ft, tmin, lb1, out;
    std::vector<unsigned long long> mask;
    GpuCtx *ctx = nullptr;
    long long calls = 0, nodes = 0;    // statystyki: wywolania GPU, wezly z LB2 na GPU

    void init(int cap, int M) {
        ft.resize((size_t)cap * M); tmin.resize((size_t)cap * M);
        lb1.resize(cap); out.resize(cap); mask.resize(cap);
        ctx = gpu_ctx_create(cap);
    }
    void release() { gpu_ctx_free(ctx); ctx = nullptr; }
};

#endif

/**
 * Klasa zawierajaca algorytmy optymalizacji
 */
class Solver : public Problem
{
    // dane w plaskich tablicach (szybszy dostep niz wektor wektorow)
    std::vector<int> P;     // P[j*M + m]  - czas zadania j na maszynie m
    std::vector<int> TL;    // TL[j*M + m] - ogon: suma czasow zadania j na maszynach za m

    // LB2: dla kazdej pary maszyn (m1 < m2) kolejnosc Johnsona i dane w tej kolejnosci
    int K = 0;                          // liczba par maszyn
    std::vector<int> pair_m1, pair_m2;  // maszyny pary k
    std::vector<int> JO;                // JO[k*N + i]   - i-te zadanie w kolejnosci Johnsona dla pary k
    std::vector<int> JA, JB, JL;        // czas na m1, czas na m2, opoznienie (lag) dla zadania JO[k*N + i]

    std::vector<int> qneh_order;

    // work stealing
    std::vector<WorkDeque> *ws_queues = nullptr;
    std::atomic<int> idle_threads{0};       // ile watkow szuka pracy
    std::atomic<long long> pending{0};      // praca w kolejkach + praca w trakcie przetwarzania

    int lb_mode = 12;          // 1 - tylko LB1, 2 - tylko LB2, 12 - dwuetapowe
    int ub_start = 0;          // > 0: startowe UB podane przez uzytkownika
    bool ub_too_low = false;   // podane UB bylo mniejsze od optimum - nie znaleziono rozwiazania
    int split_depth_used = 0;

    // MPI (uzywane tylko przez algorytm mpi)
    bool mpi_mode = false;
    int own_best = INT_MAX;        // najlepsze rozwiazanie znalezione przez ten proces (z sekwencja)
#ifdef USE_MPI
    int last_sent_ub = INT_MAX;    // ostatnie UB wyslane koordynatorowi
    std::deque<std::vector<int>> send_buffers;   // bufory trwajacych wysylek MPI_Isend
    std::deque<MPI_Request> send_requests;
    void mpi_coordinator(int split_depth, int nprocs);
    void mpi_worker();
#endif

    long long visited_nodes = 0;
    long long steals = 0;
    // dane do wykresow
    bool track_lb = false;         // sledzenie globalnego LB w czasie (wlaczane opcja --ub-log)
    std::multiset<int> live_lbs;   // LB pracy jeszcze nieskonczonej (w kolejkach i w trakcie)
    std::vector<UBRecord> lb_log;
    int root_lb = 0;
    std::vector<ProfileRecord> profile;
    void lb_track_add(int lb);
    void lb_track_add_all(const std::vector<int> &lbs);
    void lb_track_remove(int lb);
    void lb_track_log();
    void profile_add(int worker, double start_ms, double end_ms);

    long long gpu_batches = 0;     // gpu: liczba wywolan GPU
    long long gpu_nodes = 0;       // gpu: wezly, dla ktorych GPU liczylo LB2
    std::string gpu_device;
    long long subproblem_count = 0;
    int qneh_Cmax = 0;

    // log poprawy UB
    std::chrono::high_resolution_clock::time_point t_start;
    std::vector<UBRecord> ub_log;
    bool verbose = false;

    void prepare();
    void prepare_flat_data();
    void prepare_johnson();
    void update_finish_time(const int *parent_ft, int job, int *next_ft) const;
    void node_stats(const char *is_used, LBStats &s) const;
    void build_compact(const char *is_used, LBStats &s) const;
    int lb1_child(const int *ft, const LBStats &s, int job, int *tmin) const;
    int lb_child(const int *ft, const char *parent_is_used, int remaining, LBStats &s, int job, int up, int *tmin) const;
    int lb_node(Workspace &w, int depth);
    void expand(const int *ft, const char *is_used, int depth, Workspace &w, std::vector<Child_node> &out, bool sort_children);
    void load_node(Workspace &w, const std::vector<int> &prefix) const;
    void try_update_UB(int value, const std::vector<int> &seq);   // bezpieczne watkowo
    double elapsed_ms() const;

    void bb(int depth, Workspace &w, long long &visited);
    void donate_work(Workspace &w, int depth);
    void generate_subproblems(int target_depth, int depth, Workspace &w,
                              std::vector<std::vector<int>> &subproblems, long long &prep_visited);
    void split_tree(int split_depth, std::vector<std::vector<int>> &subproblems, long long &prep_visited,
                    long long target = 0);
    long long run_ws(std::vector<std::vector<int>> &subproblems, int gpu_batch = 0);
#ifdef USE_CUDA
    bool gpu_start();
    long long gpu_dfs(std::vector<int> &stack, int batch, Workspace &w, GpuBatch &g,
                      std::vector<int> *pulled_lbs = nullptr);
    bool pull_item(std::vector<int> &stack, Workspace &w, std::vector<int> &pulled_lbs);
    void donate_stack(std::vector<int> &stack, Workspace &w);
    void push_record(std::vector<int> &stack, const Workspace &w, int depth, int lb) const;
#endif
    void comm_poll();   // MPI: wymiana UB z koordynatorem (wywolywane tylko przez watek 0 wykonawcy)

public:
    Solver(const std::string &data_file): Problem(data_file){};
    void set_verbose(bool v) { verbose = v; }
    void set_lb_mode(int mode) { lb_mode = mode; }
    void set_ub_start(int ub) { ub_start = ub; }
    void finish();
    void start_clock() { t_start = std::chrono::high_resolution_clock::now(); }

    void alg_QNEH();
    void alg_BRANCH_AND_BOUND();
    void alg_BRANCH_AND_BOUND_OMP(int split_depth = -1);
    void alg_BRANCH_AND_BOUND_WS(int split_depth = -1);
    void alg_BRANCH_AND_BOUND_MPI(int split_depth = -1);
    void alg_BRANCH_AND_BOUND_GPU(int batch = 4096);
    void alg_BRANCH_AND_BOUND_HYBRID(int split_depth = -1, int batch = 4096);
    void set_track_lb(bool t) { track_lb = t; }
    const std::vector<UBRecord>& get_lb_log() const { return lb_log; }
    const std::vector<ProfileRecord>& get_profile() const { return profile; }

    long long get_visited() const { return visited_nodes; }
    long long get_steals() const { return steals; }
    long long get_subproblems() const { return subproblem_count; }
    int get_qneh_Cmax() const { return qneh_Cmax; }
    int get_split_depth() const { return split_depth_used; }
    long long get_gpu_batches() const { return gpu_batches; }
    long long get_gpu_nodes() const { return gpu_nodes; }
    const std::string &get_gpu_device() const { return gpu_device; }
    bool get_ub_too_low() const { return ub_too_low; }
    const std::vector<UBRecord>& get_ub_log() const { return ub_log; }
};

double Solver::elapsed_ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();
}

/**
 * Zapis nowego najlepszego rozwiazania. Wywolywane rzadko, wiec sekcja krytyczna nie spowalnia obliczen.
 */
void Solver::try_update_UB(int value, const std::vector<int> &seq) {
    if (value >= Cmax.load()) return;
    #pragma omp critical(ub_update)
    {
        if (value < Cmax.load()) {
            Cmax.store(value);
            sequence = seq;
            own_best = value;
            UBRecord r{elapsed_ms(), value, omp_get_thread_num()};
            ub_log.push_back(r);
            if (verbose) std::cout << "Nowe UB: " << value << "  (" << r.time_ms << " ms)\n";
        }
    }
}

/*DANE DO WYKRESOW*****************************************************************************************/

/*
 * Globalne LB w czasie: kazda praca (podproblem, oddany wezel, paczka MPI) ma swoje oszacowanie, ktore
 * ogranicza z dolu wszystkie rozwiazania w jej poddrzewie. Dopoki praca jest w kolejce albo w trakcie,
 * jej LB jest w zbiorze live_lbs. Najlepsze mozliwe rozwiazanie nie moze byc lepsze niz
 * min(LB pracy jeszcze nieskonczonej, UB) - to jest globalne LB; gdy cala praca sie skonczy, LB = UB.
 */
void Solver::lb_track_log() {   // wolane w sekcji krytycznej lb_track
    int cur = live_lbs.empty() ? Cmax.load() : std::min(*live_lbs.begin(), Cmax.load());
    if (lb_log.empty() || lb_log.back().value != cur) lb_log.push_back({elapsed_ms(), cur, omp_get_thread_num()});
}

void Solver::lb_track_add(int lb) {
    #pragma omp critical(lb_track)
    {
        live_lbs.insert(lb);
        lb_track_log();
    }
}

void Solver::lb_track_add_all(const std::vector<int> &lbs) {   // podzial na starcie - jeden punkt wykresu
    #pragma omp critical(lb_track)
    {
        live_lbs.insert(lbs.begin(), lbs.end());
        lb_track_log();
    }
}

void Solver::lb_track_remove(int lb) {
    #pragma omp critical(lb_track)
    {
        auto it = live_lbs.find(lb);
        if (it != live_lbs.end()) live_lbs.erase(it);
        lb_track_log();
    }
}

void Solver::profile_add(int worker, double start_ms, double end_ms) {
    #pragma omp critical(profile)
    profile.push_back({worker, start_ms, end_ms});
}

/*PRZYGOTOWANIE DANYCH**************************************************************************************/

void Solver::prepare_flat_data() {
    P.assign(N * M, 0);
    TL.assign(N * M, 0);
    for (int j = 0; j < N; j++) {
        for (int m = 0; m < M; m++) {
            P[j * M + m] = times[j].p[m];
            TL[j * M + m] = tails[j][m];
        }
    }
}

/**
 * Kolejnosc Johnsona dla dwumaszynowej relaksacji z opoznieniami (regula Mittena):
 * grupa A (p1 <= p2) rosnaco po p1 + lag, grupa B (p1 > p2) malejaco po p2 + lag.
 */
void Solver::prepare_johnson() {
    K = M * (M - 1) / 2;
    pair_m1.clear(); pair_m2.clear();
    JO.assign(K * N, 0); JA.assign(K * N, 0); JB.assign(K * N, 0); JL.assign(K * N, 0);

    int k = 0;
    for (int m1 = 0; m1 < M; m1++) {
        for (int m2 = m1 + 1; m2 < M; m2++, k++) {
            pair_m1.push_back(m1);
            pair_m2.push_back(m2);

            auto lag = [&](int j) { return TL[j * M + m1] - TL[j * M + m2] - P[j * M + m2]; };
            std::vector<int> groupA, groupB;
            for (int j = 0; j < N; j++) {
                int a = P[j * M + m1] + lag(j);
                int b = P[j * M + m2] + lag(j);
                if (a <= b) groupA.push_back(j); else groupB.push_back(j);
            }
            // stable_sort: przy remisach kolejnosc indeksow - wynik taki sam na kazdym kompilatorze
            std::stable_sort(groupA.begin(), groupA.end(), [&](int x, int y) {
                return P[x * M + m1] + lag(x) < P[y * M + m1] + lag(y);
            });
            std::stable_sort(groupB.begin(), groupB.end(), [&](int x, int y) {
                return P[x * M + m2] + lag(x) > P[y * M + m2] + lag(y);
            });

            int i = 0;
            for (int j : groupA) { JO[k * N + i] = j; i++; }
            for (int j : groupB) { JO[k * N + i] = j; i++; }
            for (i = 0; i < N; i++) {
                int j = JO[k * N + i];
                JA[k * N + i] = P[j * M + m1];
                JB[k * N + i] = P[j * M + m2];
                JL[k * N + i] = lag(j);
            }
        }
    }
}

/**
 * Algorytm QNEH (NEH z akceleracja Taillarda)
 */
void Solver::alg_QNEH(){
    // stable_sort: zadania o rownej sumie czasow zostaja w kolejnosci indeksow (deterministycznie)
    std::stable_sort(sequence.begin(),sequence.end(),[&](int a, int b) {
        int sum_a=std::accumulate(times[a].p.begin(),times[a].p.end(),0);
        int sum_b=std::accumulate(times[b].p.begin(),times[b].p.end(),0);
        return sum_a > sum_b;
    });

    std::vector<int> temp_sequence;
    std::vector<std::vector<Elem_of_qneh_graph>> graph(M);

    for(int i=0; i<(int)sequence.size(); i++){
        int best_Cmax=INT_MAX;
        int best_pos=0;

        std::vector<Elem_of_qneh_graph> temp_element(M);

        for(int k=0;k<M;k++){
            temp_element[k].duration=times[sequence[i]].p[k];
        }

        for(int j=0;j<=(int)temp_sequence.size();j++){
            int temp_Cmax=0;

            for(int k=0; k<M; k++){
                int left_et= ((j!=0) ? graph[k][j-1].end_time : 0);
                int up_et= ((k!=0) ? temp_element[k-1].end_time : 0);
                temp_element[k].end_time= std::max(left_et,up_et)+temp_element[k].duration;

                int right_iet= ((j!=(int)temp_sequence.size())?graph[k][j].inverse_end_time : 0);
                temp_Cmax=std::max(temp_Cmax, right_iet +temp_element[k].end_time);
            }

            if(temp_Cmax<best_Cmax){
                best_Cmax=temp_Cmax;
                best_pos=j;
            }
        }

        temp_sequence.insert(temp_sequence.begin()+best_pos,sequence[i]);
        for(int k=0;k<M;k++){
            graph[k].insert(graph[k].begin()+best_pos,{temp_element[k].duration,0,0});
        }

        for(int k=0; k<M; k++){
            for(int j=best_pos; j<(int)temp_sequence.size();j++){
                int left_et=(j!=0)?graph[k][j-1].end_time:0;
                int up_et=(k!=0)?graph[k-1][j].end_time:0;
                graph[k][j].end_time=std::max(left_et,up_et)+graph[k][j].duration;
            }
        }

        for(int k=M-1; k>=0; k--){
            for(int j=best_pos; j>=0;j--){
                int right_iet=(j!=((int)temp_sequence.size()-1))?graph[k][j+1].inverse_end_time:0;
                int down_iet=(k!=(M-1))?graph[k+1][j].inverse_end_time:0;
                graph[k][j].inverse_end_time=std::max(right_iet,down_iet)+graph[k][j].duration;
            }
        }
    }
    Cmax=graph[0][0].inverse_end_time;
    sequence=temp_sequence;
    qneh_Cmax = Cmax.load();
    ub_log.push_back({elapsed_ms(), qneh_Cmax, 0});
    if (verbose) std::cout << "UB z QNEH: " << qneh_Cmax << "\n";
}

/**
 * Wspolne przygotowanie dla wszystkich wariantow B&B: QNEH jako startowe UB, dane do LB
 */
void Solver::prepare() {
    alg_QNEH();
    qneh_order = sequence;
    // startowe UB od uzytkownika: odcinamy wszystko, co nie jest lepsze niz ub_start + 1,
    // wiec algorytm znajdzie rozwiazanie z Cmax <= ub_start (jesli istnieje)
    if (ub_start > 0 && ub_start + 1 < Cmax.load()) Cmax.store(ub_start + 1);
    prepare_flat_data();
    prepare_johnson();
    visited_nodes = 0;
    steals = 0;
    subproblem_count = 0;

    // LB korzenia - pierwszy punkt wykresu zbieznosci LB
    Workspace w;
    w.init(N, M);
    root_lb = std::min(lb_node(w, 0), Cmax.load());
    lb_log.clear();
    lb_log.push_back({elapsed_ms(), root_lb, 0});
}

/**
 * Po zakonczeniu: jesli podane UB bylo mniejsze od optimum, zadne rozwiazanie nie zostalo znalezione
 * i Cmax nie odpowiada sekwencji - wracamy do rozwiazania z QNEH i zaznaczamy to.
 */
void Solver::finish() {
    if (Cmax.load() != calculate_Cmax(sequence)) {
        ub_too_low = true;
        Cmax.store(calculate_Cmax(sequence));
    }
}

/*OSZACOWANIA**********************************************************************************************/

void Solver::update_finish_time(const int *parent_ft, int job, int *next_ft) const {
    const int *p = &P[job * M];
    next_ft[0] = parent_ft[0] + p[0];
    for (int m = 1; m < M; m++) {
        next_ft[m] = std::max(next_ft[m - 1], parent_ft[m]) + p[m];
    }
}

/**
 * Sumy czasow i dwa najmniejsze ogony niezaplanowanych zadan - raz na wezel-rodzica, O(N*M).
 */
void Solver::node_stats(const char *is_used, LBStats &s) const {
    s.compact_ready = false;
    for (int m = 0; m < M; m++) { s.R[m] = 0; s.min1[m] = INT_MAX; s.min2[m] = INT_MAX; s.arg1[m] = -1; }
    for (int j = 0; j < N; j++) {
        if (is_used[j]) continue;
        const int *p = &P[j * M];
        const int *t = &TL[j * M];
        for (int m = 0; m < M; m++) {
            s.R[m] += p[m];
            if (t[m] < s.min1[m]) { s.min2[m] = s.min1[m]; s.min1[m] = t[m]; s.arg1[m] = j; }
            else if (t[m] < s.min2[m]) { s.min2[m] = t[m]; }
        }
    }
}

/**
 * Dwuetapowe dolne oszacowanie wezla:
 *   LB1 - jednomaszynowe, z danych rodzica w O(M),
 *   LB2 - dwumaszynowe (wszystkie pary, Johnson z opoznieniami), liczone tylko gdy LB1 nie odcina.
 * lb_mode = 1 lub 2 - tylko jedno z oszacowan (do porownania wariantow).
 *
 * ft             - czasy zakonczenia wezla
 * parent_is_used - zadania zaplanowane u rodzica (bez 'job'); s musi byc policzone z tej samej tablicy
 * remaining      - liczba niezaplanowanych zadan w wezle
 * s              - dane rodzica (node_stats), job - zadanie dodane wzgledem rodzica (-1: wezel bez rodzica)
 * up        - aktualne UB; gdy oszacowanie osiagnie up, liczenie konczy sie wczesniej (wezel i tak odpada)
 */
/**
 * LB1 dziecka (O(M), z danych rodzica) - wynik nie mniejszy niz ft[M-1]. Wypelnia tmin (najmniejsze ogony
 * niezaplanowanych zadan), potrzebne tez w LB2. Przy lb_mode == 2 LB1 nie jest uzywane (zwraca ft[M-1]).
 */
int Solver::lb1_child(const int *ft, const LBStats &s, int job, int *tmin) const {
    int lb = ft[M - 1];
    for (int m = 0; m < M; m++) {
        int r = s.R[m];
        int t = s.min1[m];
        if (job >= 0) {
            r -= P[job * M + m];
            if (s.arg1[m] == job) t = s.min2[m];
        }
        tmin[m] = t;
        if (lb_mode != 2) lb = std::max(lb, ft[m] + r + t);
    }
    return lb;
}

int Solver::lb_child(const int *ft, const char *parent_is_used, int remaining, LBStats &s, int job, int up, int *tmin) const {
    int lb = ft[M - 1];
    if (remaining == 0 || lb >= up) return lb;

    // 1. LB1 - jednomaszynowe
    lb = lb1_child(ft, s, job, tmin);
    if (lb >= up || lb_mode == 1) return lb;

    // 2. LB2 - dwumaszynowe
    if (!s.compact_ready) build_compact(parent_is_used, s);
    const int cnt = s.cnt;
    for (int k = 0; k < K; k++) {
        const int m2 = pair_m2[k];
        int t1 = ft[pair_m1[k]];
        int t2 = ft[m2];
        const int *cj = &s.cj[k * N];
        const int *a = &s.ca[k * N];
        const int *b = &s.cb[k * N];
        const int *l = &s.cl[k * N];
        for (int i = 0; i < cnt; i++) {
            if (cj[i] != job) {
                t1 += a[i];
                t2 = std::max(t2, t1 + l[i]) + b[i];
            }
        }
        lb = std::max(lb, t2 + tmin[m2]);
        if (lb >= up) return lb;
    }
    return lb;
}

/**
 * Niezaplanowane zadania rodzica w kolejnosci Johnsona dla kazdej pary maszyn - raz na rodzica, O(K*N).
 */
void Solver::build_compact(const char *is_used, LBStats &s) const {
    int cnt = 0;
    for (int k = 0; k < K; k++) {
        const int *order = &JO[k * N];
        int c = 0;
        for (int i = 0; i < N; i++) {
            int j = order[i];
            if (!is_used[j]) {
                s.cj[k * N + c] = j;
                s.ca[k * N + c] = JA[k * N + i];
                s.cb[k * N + c] = JB[k * N + i];
                s.cl[k * N + c] = JL[k * N + i];
                c++;
            }
        }
        cnt = c;
    }
    s.cnt = cnt;
    s.compact_ready = true;
}

/**
 * Oszacowanie wezla zaladowanego do w na glebokosci depth (np. podproblemu przed przetworzeniem).
 */
int Solver::lb_node(Workspace &w, int depth) {
    node_stats(w.is_used.data(), w.st);
    return lb_child(w.ft[depth].data(), w.is_used.data(), N - depth, w.st, -1,
                    Cmax.load(), w.tmin.data());
}

/**
 * Rozwiniecie wezla: oszacowanie wszystkich dzieci, zostaja tylko te z LB < UB.
 * Dzieci generowane w kolejnosci QNEH; przy sort_children - stabilnie sortowane rosnaco po LB
 * (przy rownym LB zostaje kolejnosc QNEH, wiec wynik jest deterministyczny).
 */
void Solver::expand(const int *ft, const char *is_used, int depth, Workspace &w, std::vector<Child_node> &out, bool sort_children) {
    out.clear();
    node_stats(is_used, w.st);
    const int remaining = N - depth - 1;

    for (int job : qneh_order) {
        if (is_used[job]) continue;
        update_finish_time(ft, job, w.tmp_ft.data());
        int up = Cmax.load();
        int lb = lb_child(w.tmp_ft.data(), is_used, remaining, w.st, job, up, w.tmin.data());
        if (lb < up) out.push_back({job, lb});
    }

    if (sort_children) {
        // sortowanie przez wstawianie: dzieci jest najwyzej N, wiec jest szybkie, nie alokuje pamieci
        // i jest stabilne (przy rownym LB zostaje kolejnosc QNEH)
        for (int i = 1; i < (int)out.size(); i++) {
            Child_node x = out[i];
            int k = i;
            while (k > 0 && out[k - 1].lb > x.lb) {
                out[k] = out[k - 1];
                k--;
            }
            out[k] = x;
        }
    }
}

/**
 * Ustawia w buforach watku wezel o podanym poczatku permutacji (prefix).
 */
void Solver::load_node(Workspace &w, const std::vector<int> &prefix) const {
    std::fill(w.is_used.begin(), w.is_used.end(), 0);
    std::fill(w.ft[0].begin(), w.ft[0].end(), 0);
    for (int d = 0; d < (int)prefix.size(); d++) {
        int job = prefix[d];
        w.is_used[job] = 1;
        w.used[d] = job;
        update_finish_time(w.ft[d].data(), job, w.ft[d + 1].data());
    }
}

/*B&B - REKURENCYJNY DFS (wspolny dla seq, omp i ws)************************************************/

/**
 * Wezel na glebokosci depth jest w buforach w (ft[depth], is_used, used[0..depth-1]).
 */
void Solver::bb(int depth, Workspace &w, long long &visited) {
    visited++;
    if (mpi_mode && w.tid == 0 && (visited & 1023) == 0) comm_poll();   // MPI: co 1024 wezly
    const int *ft = w.ft[depth].data();

    if (depth == N) {
        try_update_UB(ft[M - 1], w.used);
        return;
    }

    std::vector<Child_node> &children = w.children[depth];
    expand(ft, w.is_used.data(), depth, w, children, true);

    for (int i = 0; i < (int)children.size(); i++) {   // rozmiar sprawdzany co obrot - donate_work moze go zmniejszyc
        w.pos[depth] = i;
        if (w.share && idle_threads.load() > 0) donate_work(w, depth);

        const Child_node child = children[i];
        if (child.lb < Cmax.load()) {
            w.is_used[child.job] = 1;
            w.used[depth] = child.job;
            update_finish_time(ft, child.job, w.ft[depth + 1].data());
            bb(depth + 1, w, visited);
            w.is_used[child.job] = 0;
        }
    }
}

void Solver::alg_BRANCH_AND_BOUND(){
    prepare();
    Workspace w;
    w.init(N, M);
    long long visited = 0;
    bb(0, w, visited);
    visited_nodes = visited;
}

/*OPENMP - PODZIAL NA PODPROBLEMY**************************************************************************/

/**
 * Rozwija drzewo do glebokosci target_depth (dzieci w kolejnosci QNEH) i zbiera wezly z tej glebokosci.
 * Liczy tylko wezly rozwiniete tutaj; wezly z glebokosci target_depth zostana policzone,
 * gdy watek zacznie je przetwarzac.
 */
void Solver::generate_subproblems(int target_depth, int depth, Workspace &w,
                                  std::vector<std::vector<int>> &subproblems, long long &prep_visited) {
    if (depth == target_depth || depth == N) {
        subproblems.emplace_back(w.used.begin(), w.used.begin() + depth);
        return;
    }
    prep_visited++;

    const int *ft = w.ft[depth].data();
    std::vector<Child_node> &children = w.children[depth];
    expand(ft, w.is_used.data(), depth, w, children, false);

    for (const auto &child : children) {
        w.is_used[child.job] = 1;
        w.used[depth] = child.job;
        update_finish_time(ft, child.job, w.ft[depth + 1].data());
        generate_subproblems(target_depth, depth + 1, w, subproblems, prep_visited);
        w.is_used[child.job] = 0;
    }
}

/**
 * Podzial drzewa na podproblemy dla omp, ws i mpi. Przy split_depth < 0 glebokosc jest dobierana automatycznie:
 * najmniejsza, przy ktorej podproblemow jest co najmniej target (domyslnie 2000 na watek) - drobny podzial
 * daje rowne obciazenie, a jednoczesnie nie ma za duzo podproblemow dla wiekszych instancji.
 */
void Solver::split_tree(int split_depth, std::vector<std::vector<int>> &subproblems, long long &prep_visited,
                        long long target) {
    Workspace w;
    w.init(N, M);

    if (split_depth >= 0) {
        split_depth_used = std::min(split_depth, N);
        generate_subproblems(split_depth_used, 0, w, subproblems, prep_visited);
        return;
    }

    if (target <= 0) target = 2000LL * omp_get_max_threads();
    for (int d = 1; d <= N; d++) {
        subproblems.clear();
        long long visited_here = 0;
        generate_subproblems(d, 0, w, subproblems, visited_here);
        split_depth_used = d;
        prep_visited = visited_here;
        if ((long long)subproblems.size() >= target || subproblems.empty()) break;
    }
}

/*OPENMP - PODZIAL STATYCZNY + schedule(dynamic)*********************************************************/

void Solver::alg_BRANCH_AND_BOUND_OMP(int split_depth) {
    prepare();

    long long total_visited = 0;
    std::vector<std::vector<int>> subproblems;
    split_tree(split_depth, subproblems, total_visited);
    subproblem_count = (long long)subproblems.size();

    // LB kazdego podproblemu (tylko do wykresu zbieznosci LB)
    std::vector<int> sub_lb(subproblems.size(), 0);
    if (track_lb) {
        Workspace w;
        w.init(N, M);
        for (size_t i = 0; i < subproblems.size(); i++) {
            load_node(w, subproblems[i]);
            sub_lb[i] = lb_node(w, (int)subproblems[i].size());
        }
        lb_track_add_all(sub_lb);
    }

    #pragma omp parallel reduction(+:total_visited)
    {
        Workspace w;
        w.init(N, M);
        long long local_visited = 0;
        const int tid = omp_get_thread_num();
        double t_begin = elapsed_ms();

        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < (int)subproblems.size(); i++) {
            load_node(w, subproblems[i]);
            int depth = (int)subproblems[i].size();
            if (lb_node(w, depth) < Cmax.load()) {
                bb(depth, w, local_visited);
            }
            if (track_lb) lb_track_remove(sub_lb[i]);
        }
        profile_add(tid, t_begin, elapsed_ms());   // omp: watek pracuje od startu do konca swojej czesci

        total_visited += local_visited;
    }

    visited_nodes = total_visited;
}

/*WS - WORK STEALING****************************************************************************************/

/**
 * Oddanie pracy (wywolywane tylko w trybie ws, gdy jakis watek nie ma co robic, a nasza kolejka jest pusta).
 * Szukamy NAJPLYTSZEGO poziomu biezacego poddrzewa, na ktorym zostaly jeszcze nierozpoczete dzieci,
 * i wkladamy je wszystkie do wlasnej kolejki - stamtad moze je ukrasc bezczynny watek.
 * Najplytszy poziom = najwieksze poddrzewa, wiec jedna kradziez przekazuje duzo pracy.
 * Jesli nikt ich nie ukradnie, watek sam je pozniej zdejmie z kolejki - praca nie ginie.
 */
void Solver::donate_work(Workspace &w, int depth) {
    WorkDeque &my = (*ws_queues)[w.tid];

    omp_set_lock(&my.lock);
    bool empty = my.q.empty();
    omp_unset_lock(&my.lock);
    if (!empty) return;   // w kolejce juz cos jest - bezczynny watek moze to wziac

    for (int d = w.base_depth; d <= depth; d++) {
        std::vector<Child_node> &ch = w.children[d];
        int first = w.pos[d] + 1;           // dzieci od 'first' nie byly jeszcze rozpoczete
        int count = (int)ch.size() - first;
        if (count <= 0) continue;

        pending += count;                   // PRZED wlozeniem do kolejki (patrz warunek konca w ws)
        omp_set_lock(&my.lock);
        // od najgorszego, zeby najlepsze dziecko bylo na koncu kolejki (wlasciciel bierze z konca)
        for (int i = (int)ch.size() - 1; i >= first; i--) {
            BBNode node;
            node.used.assign(w.used.begin(), w.used.begin() + d);
            node.used.push_back(ch[i].job);
            node.lb = ch[i].lb;
            my.q.push_back(std::move(node));
        }
        omp_unset_lock(&my.lock);
        if (track_lb) for (int i = (int)ch.size() - 1; i >= first; i--) lb_track_add(ch[i].lb);
        ch.resize(first);                   // te dzieci nie beda juz przetwarzane tutaj
        return;
    }
}

/**
 * Work stealing:
 *  1. drzewo jest rozwijane do glebokosci split_depth, a podproblemy rozdawane po kolei do prywatnych kolejek,
 *  2. watek bierze prace z KONCA wlasnej kolejki i przeszukuje ja rekurencyjnym DFS (bb),
 *  3. watek bez pracy kradnie z POCZATKU kolejki innego watku (najplytsze, najwieksze poddrzewa),
 *  4. gdy jakis watek jest bezczynny, pracujace watki oddaja nierozpoczete dzieci z najplytszego poziomu.
 * Najlepsze rozwiazanie (UB) jest wspolne dla wszystkich watkow.
 */
void Solver::alg_BRANCH_AND_BOUND_WS(int split_depth) {
    prepare();

    long long prep_visited = 0;
    std::vector<std::vector<int>> subproblems;
    split_tree(split_depth, subproblems, prep_visited);
    subproblem_count = (long long)subproblems.size();

    visited_nodes = prep_visited + run_ws(subproblems);
}

/**
 * Przeszukanie listy podproblemow work stealingiem na wszystkich watkach. Zwraca liczbe odwiedzonych wezlow.
 * Uzywane przez ws (cale drzewo) i przez wykonawce MPI (kolejne paczki od koordynatora).
 */
long long Solver::run_ws(std::vector<std::vector<int>> &subproblems, int gpu_batch) {
    (void)gpu_batch;   // bez CUDA nieuzywane
    long long total_visited = 0;
    int num_threads = omp_get_max_threads();
    std::vector<WorkDeque> queues(num_threads);
    std::vector<long long> stolen(num_threads, 0);
    ws_queues = &queues;
    idle_threads = 0;
    pending = (long long)subproblems.size();   // praca w kolejkach + praca w trakcie przetwarzania

    // podproblemy po kolei do watkow; w kazdej kolejce od konca, zeby watek zaczynal od najlepszego
    Workspace wl;
    std::vector<int> start_lbs;
    if (track_lb) wl.init(N, M);
    for (int i = (int)subproblems.size() - 1; i >= 0; i--) {
        BBNode node;
        if (track_lb) {   // LB podproblemu tylko do wykresu zbieznosci LB
            load_node(wl, subproblems[i]);
            node.lb = lb_node(wl, (int)subproblems[i].size());
            start_lbs.push_back(node.lb);
        }
        node.used = std::move(subproblems[i]);
        queues[i % num_threads].q.push_back(std::move(node));
    }
    if (track_lb) lb_track_add_all(start_lbs);

    #pragma omp parallel num_threads(num_threads) reduction(+:total_visited)
    {
        int tid = omp_get_thread_num();
        long long local_visited = 0;
        bool idle = false;
        Workspace w;
        w.init(N, M);
        w.tid = tid;
        w.share = (num_threads > 1);
#ifdef USE_CUDA
        GpuBatch g;                                 // hybryda: wlasne bufory i kolejka CUDA watku
        std::vector<int> stack;
        std::vector<int> pulled;                    // prace dobrane z kolejki do paczki
        if (gpu_batch > 0) g.init(gpu_batch + N, M);
#endif

        while (true) {
            BBNode node;
            bool has_work = false;

            // 1. Wlasna kolejka - z konca
            omp_set_lock(&queues[tid].lock);
            if (!queues[tid].q.empty()) {
                node = std::move(queues[tid].q.back());
                queues[tid].q.pop_back();
                has_work = true;
            }
            omp_unset_lock(&queues[tid].lock);

            // 2. Kradziez - z poczatku kolejki innego watku
            if (!has_work) {
                if (!idle) { idle = true; idle_threads++; }
                if (pending.load() == 0) break;          // nigdzie nie ma juz pracy - koniec
                for (int step = 1; step < num_threads && !has_work; step++) {
                    int victim = (tid + step) % num_threads;
                    omp_set_lock(&queues[victim].lock);
                    if (!queues[victim].q.empty()) {
                        node = std::move(queues[victim].q.front());
                        queues[victim].q.pop_front();
                        has_work = true;
                    }
                    omp_unset_lock(&queues[victim].lock);
                }
                if (!has_work) {                         // ktos jeszcze liczy - czekamy
                    if (mpi_mode && tid == 0) comm_poll();
                    std::this_thread::yield();
                    continue;
                }
                stolen[tid]++;
            }
            if (idle) { idle = false; idle_threads--; }

            // 3. Przeszukanie poddrzewa: rekurencyjny DFS (ws) albo DFS z paczkami na GPU (hybryda)
            const double t_begin = elapsed_ms();
            load_node(w, node.used);
            int depth = (int)node.used.size();
            int lb = lb_node(w, depth);
            if (lb < Cmax.load()) {
                w.base_depth = depth;
#ifdef USE_CUDA
                if (gpu_batch > 0) {
                    stack.clear();
                    push_record(stack, w, depth, lb);
                    pulled.clear();
                    local_visited += gpu_dfs(stack, gpu_batch, w, g, &pulled);
                } else
#endif
                bb(depth, w, local_visited);
            }
            if (track_lb) lb_track_remove(node.lb);
            profile_add(tid, t_begin, elapsed_ms());
            pending--;   // ta praca skonczona (oddane z niej czesci maja wlasne wpisy w pending)
#ifdef USE_CUDA
            // hybryda: prace dobrane z kolejki do tej samej paczki tez sa juz skonczone
            if (track_lb) for (int plb : pulled) lb_track_remove(plb);
            pending -= (long long)pulled.size();
            pulled.clear();
#endif
        }
#ifdef USE_CUDA
        if (gpu_batch > 0) {
            #pragma omp critical(gpu_stats)
            { gpu_batches += g.calls; gpu_nodes += g.nodes; }
            g.release();
        }
#endif
        total_visited += local_visited;
    }

    ws_queues = nullptr;
    for (auto s : stolen) steals += s;
    return total_visited;
}

/*MPI - KOORDYNATOR I WYKONAWCY****************************************************************************/

/*
 * Model koordynator-wykonawca (punkt 3 sprawozdania):
 *  - proces 0 (koordynator) dzieli drzewo na podproblemy i wydaje je paczkami na zadanie wykonawcow
 *    (dynamiczny przydzial: kto skonczy, dostaje kolejna paczke - dziala tez przy roznej szybkosci komputerow),
 *  - procesy 1..P-1 (wykonawcy) przeszukuja paczke work stealingiem na wszystkich swoich watkach (run_ws),
 *  - nowe UB wykonawca wysyla koordynatorowi nieblokujaco (MPI_Isend), a koordynator przekazuje je pozostalym;
 *    wykonawca sprawdza przychodzace UB bez zatrzymywania obliczen (MPI_Iprobe) - robi to tylko watek 0,
 *  - koniec: gdy paczki sie skoncza, kazdy wykonawca dostaje STOP i odsyla swoje statystyki;
 *    koordynator konczy, gdy dostanie statystyki od wszystkich.
 * Kazdy proces sam czyta plik instancji i liczy QNEH (deterministycznie ten sam wynik), wiec przesylane sa
 * tylko poczatki permutacji i wartosci UB.
 */

#ifdef USE_MPI

enum MpiTag { TAG_REQUEST = 1, TAG_WORK = 2, TAG_STOP = 3, TAG_UB = 4, TAG_RESULT = 5 };

/**
 * Wykonawca, watek 0: odbior UB od koordynatora i wyslanie wlasnego lepszego rozwiazania.
 * Wywolywane co 1024 wezly i w czasie czekania na prace, wiec obliczenia nie sa wstrzymywane.
 */
void Solver::comm_poll() {
    // 1. przychodzace UB (od koordynatora, znalezione przez inne procesy)
    int flag = 1;
    while (true) {
        MPI_Status st;
        MPI_Iprobe(0, TAG_UB, MPI_COMM_WORLD, &flag, &st);
        if (!flag) break;
        int value = 0;
        MPI_Recv(&value, 1, MPI_INT, 0, TAG_UB, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
        #pragma omp critical(ub_update)
        {
            if (value < Cmax.load()) Cmax.store(value);   // samo ograniczenie - sekwencje ma koordynator
        }
    }

    // 2. wlasne nowe rozwiazanie -> koordynator: [wartosc, permutacja]
    if (own_best < last_sent_ub) {
        std::vector<int> msg;
        #pragma omp critical(ub_update)
        {
            msg.push_back(own_best);
            msg.insert(msg.end(), sequence.begin(), sequence.end());
        }
        last_sent_ub = msg[0];
        send_buffers.push_back(std::move(msg));
        send_requests.push_back(MPI_REQUEST_NULL);
        MPI_Isend(send_buffers.back().data(), (int)send_buffers.back().size(), MPI_INT, 0, TAG_UB,
                  MPI_COMM_WORLD, &send_requests.back());
    }

    // 3. sprzatanie zakonczonych wysylek (bufor musi zyc, dopoki wysylka trwa)
    while (!send_requests.empty()) {
        int done = 0;
        MPI_Test(&send_requests.front(), &done, MPI_STATUS_IGNORE);
        if (!done) break;
        send_requests.pop_front();
        send_buffers.pop_front();
    }
}

void Solver::mpi_coordinator(int split_depth, int nprocs) {
    const int workers = nprocs - 1;

    long long prep_visited = 0;
    std::vector<std::vector<int>> subproblems;
    split_tree(split_depth, subproblems, prep_visited, 2000LL * workers);
    subproblem_count = (long long)subproblems.size();

    // paczki: kolejne podproblemy (kolejnosc QNEH), srednio ok. 10 paczek na wykonawce
    const int chunk = std::max(1, (int)(subproblems.size() / (10 * (size_t)workers)));
    size_t next = 0;

    // do wykresow: LB podproblemow i paczka, ktora liczy kazdy wykonawca (od kiedy, ktore podproblemy)
    std::vector<int> sub_lb(subproblems.size(), 0);
    if (track_lb) {
        Workspace w;
        w.init(N, M);
        for (size_t i = 0; i < subproblems.size(); i++) {
            load_node(w, subproblems[i]);
            sub_lb[i] = lb_node(w, (int)subproblems[i].size());
        }
        lb_track_add_all(sub_lb);
    }
    std::vector<size_t> pkg_first(nprocs, 0), pkg_last(nprocs, 0);
    std::vector<double> pkg_start(nprocs, 0.0);

    std::vector<bool> stopped(nprocs, false);
    int results = 0;                      // ilu wykonawcow odeslalo juz statystyki (= zakonczylo prace)
    long long total_visited = prep_visited;
    std::vector<int> buf(N + 1);

    // jedna petla obsluguje wszystkie komunikaty w kolejnosci nadejscia; koniec, gdy kazdy wykonawca
    // dostal STOP i odeslal statystyki
    while (results < workers) {
        MPI_Status st;
        int flag = 0;
        MPI_Iprobe(MPI_ANY_SOURCE, MPI_ANY_TAG, MPI_COMM_WORLD, &flag, &st);
        if (!flag) {   // nic nie przyszlo - krotka przerwa zamiast aktywnego czekania (koordynator nie zajmuje rdzenia)
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }
        const int src = st.MPI_SOURCE;

        if (st.MPI_TAG == TAG_UB) {
            MPI_Recv(buf.data(), N + 1, MPI_INT, src, TAG_UB, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            int value = buf[0];
            if (value < Cmax.load()) {
                try_update_UB(value, std::vector<int>(buf.begin() + 1, buf.end()));
                for (int r = 1; r < nprocs; r++) {   // przekazanie pozostalym pracujacym wykonawcom
                    if (r != src && !stopped[r]) MPI_Send(&value, 1, MPI_INT, r, TAG_UB, MPI_COMM_WORLD);
                }
            }
        } else if (st.MPI_TAG == TAG_REQUEST) {
            int dummy = 0;
            MPI_Recv(&dummy, 1, MPI_INT, src, TAG_REQUEST, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            if (pkg_last[src] > pkg_first[src]) {   // poprzednia paczka tego wykonawcy skonczona
                profile_add(src, pkg_start[src], elapsed_ms());
                if (track_lb) for (size_t i = pkg_first[src]; i < pkg_last[src]; i++) lb_track_remove(sub_lb[i]);
                pkg_first[src] = pkg_last[src] = 0;
            }
            if (next < subproblems.size()) {
                pkg_first[src] = next;
                pkg_start[src] = elapsed_ms();
                // paczka: [dlugosc1, zadania1..., dlugosc2, zadania2..., ...]
                std::vector<int> msg;
                size_t end = std::min(subproblems.size(), next + (size_t)chunk);
                for (; next < end; next++) {
                    msg.push_back((int)subproblems[next].size());
                    msg.insert(msg.end(), subproblems[next].begin(), subproblems[next].end());
                }
                MPI_Send(msg.data(), (int)msg.size(), MPI_INT, src, TAG_WORK, MPI_COMM_WORLD);
                pkg_last[src] = next;
            } else {
                int dummy2 = 0;
                MPI_Send(&dummy2, 1, MPI_INT, src, TAG_STOP, MPI_COMM_WORLD);
                stopped[src] = true;
            }
        } else if (st.MPI_TAG == TAG_RESULT) {
            // statystyki wykonawcy po STOP: [odwiedzone wezly, kradzieze]
            long long stats[2] = {0, 0};
            MPI_Recv(stats, 2, MPI_LONG_LONG, src, TAG_RESULT, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            total_visited += stats[0];
            steals += stats[1];
            results++;
        } else {
            std::cerr << "Koordynator: nieoczekiwany komunikat (tag " << st.MPI_TAG << ")\n";
            MPI_Abort(MPI_COMM_WORLD, 1);
        }
    }

    visited_nodes = total_visited;
}

void Solver::mpi_worker() {
    long long total_visited = 0;
    last_sent_ub = Cmax.load();   // UB z QNEH (lub --ub) koordynator zna sam

    while (true) {
        comm_poll();                                   // wyslanie ostatniego UB przed prosba o prace
        int dummy = 0;
        MPI_Send(&dummy, 1, MPI_INT, 0, TAG_REQUEST, MPI_COMM_WORLD);

        // odpowiedz: WORK albo STOP (po drodze moga przyjsc jeszcze UB)
        MPI_Status st;
        MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
        while (st.MPI_TAG == TAG_UB) {
            comm_poll();
            MPI_Probe(0, MPI_ANY_TAG, MPI_COMM_WORLD, &st);
        }

        if (st.MPI_TAG == TAG_STOP) {
            MPI_Recv(&dummy, 1, MPI_INT, 0, TAG_STOP, MPI_COMM_WORLD, MPI_STATUS_IGNORE);
            break;
        }

        int count = 0;
        MPI_Get_count(&st, MPI_INT, &count);
        std::vector<int> msg(count);
        MPI_Recv(msg.data(), count, MPI_INT, 0, TAG_WORK, MPI_COMM_WORLD, MPI_STATUS_IGNORE);

        std::vector<std::vector<int>> subproblems;
        for (int i = 0; i < count; ) {
            int len = msg[i++];
            subproblems.emplace_back(msg.begin() + i, msg.begin() + i + len);
            i += len;
        }
        total_visited += run_ws(subproblems);
    }

    // wszystkie wysylki UB musza sie zakonczyc przed koncem programu
    for (auto &r : send_requests) MPI_Wait(&r, MPI_STATUS_IGNORE);
    send_requests.clear();
    send_buffers.clear();

    long long stats[2] = {total_visited, steals};
    MPI_Send(stats, 2, MPI_LONG_LONG, 0, TAG_RESULT, MPI_COMM_WORLD);
}

void Solver::alg_BRANCH_AND_BOUND_MPI(int split_depth) {
    int rank = 0, nprocs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);

    prepare();   // kazdy proces: QNEH, dane do LB (ten sam wynik wszedzie)
    mpi_mode = true;

    if (rank == 0) mpi_coordinator(split_depth, nprocs);
    else mpi_worker();

    mpi_mode = false;
}

#else   // bez MPI - pusta funkcja, zeby reszta programu kompilowala sie bez MS-MPI

void Solver::comm_poll() {}
void Solver::alg_BRANCH_AND_BOUND_MPI(int) {}

#endif

/*GPU - LB2 LICZONE WSADOWO NA KARCIE GRAFICZNEJ**********************************************************/

/*
 * Punkt 4 sprawozdania (Melab i in., 2012): CPU zarzadza drzewem (DFS) i liczy szybkie LB1,
 * a wezly nieodciete przez LB1 trafiaja paczkami na GPU, ktore liczy dla nich drozsze LB2.
 *
 * Paczka powstaje tak: CPU zdejmuje ze stosu kolejne (najglebsze) wezly i rozwija je, dopoki nie zbierze
 * co najmniej 'batch' dzieci. LB2 dla wszystkich tych dzieci liczy jedno wywolanie GPU. Potem dzieci kazdego
 * rodzica sa sortowane rosnaco po LB i wracaja na stos tak, ze na wierzchu jest najlepsze dziecko pierwszego
 * zdjetego rodzica - przeszukiwanie pozostaje w glab.
 * Dla batch = 1 kolejnosc jest dokladnie taka sama jak w wersji sekwencyjnej (te same wezly);
 * wieksza paczka lepiej wykorzystuje GPU, ale rozwija naraz kilka sasiednich galezi.
 *
 * Punkt 7 (hybryda): ta sama procedura dziala w kazdym watku work stealingu - watek ma wlasne bufory
 * i wlasna kolejke CUDA, wiec watki przygotowuja i wysylaja paczki niezaleznie od siebie.
 */

#ifdef USE_CUDA

/**
 * Hybryda: gdy jakis watek jest bezczynny, a kolejka tego watku pusta, oddajemy wezly z DNA stosu -
 * to najplytsze wezly (najwieksze poddrzewa), jak w donate_work dla wersji ws. Na stosie zostaje
 * co najmniej jeden wezel, zeby watek mial co robic dalej.
 */
void Solver::donate_stack(std::vector<int> &stack, Workspace &w) {
    const int R = 2 + N + M;
    const int nrec = (int)(stack.size() / R);
    if (nrec < 2) return;

    WorkDeque &my = (*ws_queues)[w.tid];
    omp_set_lock(&my.lock);
    bool empty = my.q.empty();
    omp_unset_lock(&my.lock);
    if (!empty) return;

    // wezly z najmniejsza glebokoscia leza na dnie stosu, jeden za drugim
    const int d0 = stack[0];
    int k = 0;
    while (k < nrec && stack[(size_t)k * R] == d0) k++;
    if (k == nrec) k = nrec - 1;      // zostawiamy najlepszy (lezacy najwyzej)

    pending += k;                     // PRZED wlozeniem do kolejki
    omp_set_lock(&my.lock);
    for (int i = 0; i < k; i++) {     // od dna = od najgorszego; wlasciciel bierze z konca (najlepszy)
        const int *rec = &stack[(size_t)i * R];
        BBNode node;
        node.used.assign(rec + 2, rec + 2 + rec[0]);
        node.lb = rec[1];
        my.q.push_back(std::move(node));
    }
    omp_unset_lock(&my.lock);
    if (track_lb) for (int i = 0; i < k; i++) lb_track_add(stack[(size_t)i * R + 1]);
    stack.erase(stack.begin(), stack.begin() + (size_t)k * R);
}

/**
 * Hybryda: dobranie kolejnej pracy z WLASNEJ kolejki watku na stos, gdy stos sie oproznil, a paczka dla GPU
 * nie jest jeszcze pelna - dzieki temu paczki sa duze, nawet gdy pojedyncze podproblemy sa male.
 * pulled_lbs - LB dobranych prac (do rozliczenia po oproznieniu stosu). Zwraca false, gdy kolejka jest pusta.
 */
bool Solver::pull_item(std::vector<int> &stack, Workspace &w, std::vector<int> &pulled_lbs) {
    WorkDeque &my = (*ws_queues)[w.tid];
    BBNode node;
    omp_set_lock(&my.lock);
    bool got = !my.q.empty();
    if (got) {
        node = std::move(my.q.back());
        my.q.pop_back();
    }
    omp_unset_lock(&my.lock);
    if (!got) return false;

    pulled_lbs.push_back(node.lb);
    load_node(w, node.used);
    const int depth = (int)node.used.size();
    const int lb = lb_node(w, depth);
    if (lb < Cmax.load()) push_record(stack, w, depth, lb);
    return true;
}

/**
 * Przeszukanie stosu (rekord: [glebokosc, lb, used[0..N-1], ft[0..M-1]]) az do jego oproznienia,
 * z LB2 liczonym paczkami na GPU. Zwraca liczbe odwiedzonych wezlow.
 * pulled_lbs != nullptr (hybryda): gdy stos sie oprozni, dobierana jest praca z wlasnej kolejki watku.
 */
long long Solver::gpu_dfs(std::vector<int> &stack, int batch, Workspace &w, GpuBatch &g,
                          std::vector<int> *pulled_lbs) {
    const int R = 2 + N + M;
    struct Child { int parent; int job; int lb; int gpu; };   // gpu: pozycja w paczce, -1 = LB juz gotowe
    std::vector<Child> children;
    std::vector<int> parents;     // rozwijane rodzice (rekordy jak na stosie)
    std::vector<int> rec(R);
    std::vector<int> order;       // dzieci jednego rodzica do posortowania
    std::vector<int> seq(N);
    long long visited = 0;

    while (!stack.empty()) {
        if (w.share && idle_threads.load() > 0) donate_stack(stack, w);   // hybryda: ktos czeka na prace
        if (stack.empty()) break;

        // 1. Zbieranie paczki: rozwijamy wezly ze szczytu stosu, LB1 na CPU
        children.clear();
        parents.clear();
        int nb = 0;
        int kept = 0;
        while (kept < batch) {
            if (stack.empty()) {   // hybryda: dobieramy kolejna prace, zeby paczka byla pelna
                if (pulled_lbs && pull_item(stack, w, *pulled_lbs)) continue;
                break;
            }
            std::copy(stack.end() - R, stack.end(), rec.begin());
            stack.resize(stack.size() - R);
            const int depth = rec[0];
            if (rec[1] >= Cmax.load()) continue;          // odciety po zdjeciu ze stosu (UB sie poprawilo)
            visited++;
            const int *used = &rec[2];
            const int *ft = &rec[2 + N];

            if (depth == N) {                              // pelna permutacja
                seq.assign(used, used + N);
                try_update_UB(ft[M - 1], seq);
                continue;
            }

            std::fill(w.is_used.begin(), w.is_used.end(), 0);
            unsigned long long pmask = (N == 64) ? ~0ULL : ((1ULL << N) - 1);
            for (int d = 0; d < depth; d++) {
                w.is_used[used[d]] = 1;
                pmask &= ~(1ULL << used[d]);
            }
            node_stats(w.is_used.data(), w.st);

            const int pidx = (int)(parents.size() / R);
            parents.insert(parents.end(), rec.begin(), rec.end());
            const int remaining = N - depth - 1;

            for (int job : qneh_order) {
                if (w.is_used[job]) continue;
                update_finish_time(ft, job, w.tmp_ft.data());
                const int up = Cmax.load();
                int lb = w.tmp_ft[M - 1];
                if (remaining > 0 && lb < up) lb = lb1_child(w.tmp_ft.data(), w.st, job, w.tmin.data());
                if (lb >= up) continue;

                if (remaining == 0 || lb_mode == 1) {      // lisc albo tryb bez LB2 - LB gotowe
                    children.push_back({pidx, job, lb, -1});
                } else {                                   // LB2 policzy GPU
                    std::copy(w.tmp_ft.begin(), w.tmp_ft.end(), g.ft.begin() + (size_t)nb * M);
                    std::copy(w.tmin.begin(), w.tmin.end(), g.tmin.begin() + (size_t)nb * M);
                    g.mask[nb] = pmask & ~(1ULL << job);
                    g.lb1[nb] = lb;
                    children.push_back({pidx, job, lb, nb});
                    nb++;
                }
                kept++;
            }
        }

        // 2. LB2 dla calej paczki na GPU
        if (nb > 0) {
            gpu_lb2(g.ctx, nb, g.ft.data(), g.tmin.data(), g.mask.data(), g.lb1.data(), Cmax.load(), g.out.data());
            g.calls++;
            g.nodes += nb;
            for (auto &c : children) if (c.gpu >= 0) c.lb = g.out[c.gpu];
        }

        // 3. Dzieci na stos: rodzice od ostatniego do pierwszego, zeby dzieci pierwszego byly na wierzchu;
        //    dzieci rodzica posortowane rosnaco po LB (stabilnie - przy remisie kolejnosc QNEH)
        const int nparents = (int)(parents.size() / R);
        int end = (int)children.size();
        for (int p = nparents - 1; p >= 0; p--) {
            int begin = end;
            while (begin > 0 && children[begin - 1].parent == p) begin--;

            order.clear();
            for (int i = begin; i < end; i++) if (children[i].lb < Cmax.load()) order.push_back(i);
            for (int a = 1; a < (int)order.size(); a++) {          // sortowanie przez wstawianie
                int x = order[a], b = a;
                while (b > 0 && children[order[b - 1]].lb > children[x].lb) { order[b] = order[b - 1]; b--; }
                order[b] = x;
            }

            const int *prec = &parents[(size_t)p * R];
            const int depth = prec[0];
            for (int a = (int)order.size() - 1; a >= 0; a--) {     // od najgorszego - najlepsze na wierzchu
                const Child &c = children[order[a]];
                std::copy(prec, prec + R, rec.begin());
                rec[0] = depth + 1;
                rec[1] = c.lb;
                rec[2 + depth] = c.job;
                update_finish_time(prec + 2 + N, c.job, &rec[2 + N]);
                stack.insert(stack.end(), rec.begin(), rec.end());
            }
            end = begin;
        }
    }
    return visited;
}

/**
 * Rekord stosu dla wezla zaladowanego do w (glebokosc depth, oszacowanie lb).
 */
void Solver::push_record(std::vector<int> &stack, const Workspace &w, int depth, int lb) const {
    stack.push_back(depth);
    stack.push_back(lb);
    for (int d = 0; d < N; d++) stack.push_back(d < depth ? w.used[d] : 0);
    for (int m = 0; m < M; m++) stack.push_back(w.ft[depth][m]);
}

bool Solver::gpu_start() {
    if (N > 64) {
        std::cerr << "Wersja GPU obsluguje co najwyzej 64 zadania (maska bitowa)\n";
        return false;
    }
    if (!gpu_init(N, M, K, pair_m1.data(), pair_m2.data(), JO.data(), JA.data(), JB.data(), JL.data())) {
        std::cerr << "Nie znaleziono karty CUDA\n";
        return false;
    }
    gpu_device = gpu_name();
    return true;
}

void Solver::alg_BRANCH_AND_BOUND_GPU(int batch) {
    prepare();
    if (!gpu_start()) return;
    if (batch < 1) batch = 1;

    GpuBatch g;
    g.init(batch + N, M);          // rodzic dokladany do paczki moze miec do N dzieci
    Workspace w;
    w.init(N, M);

    std::vector<int> stack;
    push_record(stack, w, 0, 0);   // korzen
    visited_nodes = gpu_dfs(stack, batch, w, g);

    gpu_batches = g.calls;
    gpu_nodes = g.nodes;
    g.release();
    gpu_free();
}

/**
 * Hybryda (punkt 7): work stealing z wersji ws, a kazdy watek przeszukuje swoja prace procedura gpu_dfs.
 */
void Solver::alg_BRANCH_AND_BOUND_HYBRID(int split_depth, int batch) {
    prepare();
    if (!gpu_start()) return;
    if (batch < 1) batch = 1;

    long long prep_visited = 0;
    std::vector<std::vector<int>> subproblems;
    split_tree(split_depth, subproblems, prep_visited);
    subproblem_count = (long long)subproblems.size();

    visited_nodes = prep_visited + run_ws(subproblems, batch);
    gpu_free();
}

#else

void Solver::alg_BRANCH_AND_BOUND_GPU(int) {
    std::cerr << "Program skompilowany bez CUDA - skompiluj nvcc z -DUSE_CUDA i plikiem gpu_lb.cu\n";
}
void Solver::alg_BRANCH_AND_BOUND_HYBRID(int, int) {
    std::cerr << "Program skompilowany bez CUDA - skompiluj nvcc z -DUSE_CUDA i plikiem gpu_lb.cu\n";
}

#endif

/*MAIN*******************************************************************************************************/

static void print_usage() {
    std::cout <<
        "Uzycie: bb.exe <plik_instancji> <algorytm> [watki] [opcje]\n"
        "  algorytm:  qneh | seq | omp | ws | mpi | gpu | hybrid\n"
        "  watki:     liczba watkow OpenMP (domyslnie: wszystkie rdzenie logiczne)\n"
        "  opcje:     --depth D       glebokosc poczatkowego podzialu dla omp i ws (domyslnie automatycznie)\n"
        "             --lb 1|2|12     tylko LB1, tylko LB2, dwuetapowe LB1->LB2 (domyslnie 12)\n"
        "             --batch P       gpu/hybrid: wielkosc paczki dla GPU (domyslnie 4096)\n"
        "             --ub U          startowe UB: szukaj tylko rozwiazan z Cmax <= U (np. znane optimum)\n"
        "             --csv PLIK      dopisz wynik do pliku CSV\n"
        "             --ub-log PLIK   zapisz UB i globalne LB w czasie do pliku CSV\n"
        "             --gantt PLIK    zapisz harmonogram najlepszego rozwiazania (wykres Gantta)\n"
        "             --profile PLIK  zapisz przedzialy pracy watkow / procesow MPI\n"
        "             --verbose       wypisuj poprawy UB na ekran\n"
        "Przyklad:    bb.exe dane\\tai20_10_0 ws 8 --csv wyniki.csv\n"
        "MPI:         mpiexec -n 5 bb.exe dane\\tai20_10_0 mpi 4   (1 koordynator + 4 wykonawcow po 4 watki)\n";
}

static std::string base_name(const std::string &path) {
    size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos) ? path : path.substr(pos + 1);
}

static bool file_is_empty(const std::string &path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    return !f || f.tellg() == 0;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        print_usage();
        return 1;
    }

    std::string file = argv[1];
    std::string alg = argv[2];
    int threads = 0;
    int depth = -1;      // -1: automatycznie
    int lb_mode = 12;
    int ub_start = 0;
    int batch = 4096;
    std::string csv_file, ub_log_file, gantt_file, profile_file;
    bool verbose = false;

    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--depth" && i + 1 < argc)        depth = std::atoi(argv[++i]);
        else if (a == "--lb" && i + 1 < argc)      lb_mode = std::atoi(argv[++i]);
        else if (a == "--ub" && i + 1 < argc)      ub_start = std::atoi(argv[++i]);
        else if (a == "--batch" && i + 1 < argc)   batch = std::atoi(argv[++i]);
        else if (a == "--csv" && i + 1 < argc)     csv_file = argv[++i];
        else if (a == "--ub-log" && i + 1 < argc)  ub_log_file = argv[++i];
        else if (a == "--gantt" && i + 1 < argc)   gantt_file = argv[++i];
        else if (a == "--profile" && i + 1 < argc) profile_file = argv[++i];
        else if (a == "--verbose")                 verbose = true;
        else if (i == 3 && !a.empty() && a[0] != '-') threads = std::atoi(a.c_str());
        else { std::cerr << "Nieznany argument: " << a << "\n"; print_usage(); return 1; }
    }

    if (alg != "qneh" && alg != "seq" && alg != "omp" && alg != "ws" && alg != "mpi" && alg != "gpu" && alg != "hybrid") {
        std::cerr << "Nieznany algorytm: " << alg << "\n";
        print_usage();
        return 1;
    }

    if (lb_mode != 1 && lb_mode != 2 && lb_mode != 12) {
        std::cerr << "Nieznany tryb LB: " << lb_mode << " (dozwolone: 1, 2, 12)\n";
        return 1;
    }

    // MPI: start, numer procesu; wynik wypisuje tylko koordynator (proces 0)
    int mpi_rank = 0, mpi_procs = 1;
    (void)mpi_rank;   // bez MPI nieuzywane
    if (alg == "mpi") {
#ifdef USE_MPI
        int provided = 0;
        // FUNNELED: MPI wywoluje tylko glowny watek (watek 0 OpenMP)
        MPI_Init_thread(&argc, &argv, MPI_THREAD_FUNNELED, &provided);
        MPI_Comm_rank(MPI_COMM_WORLD, &mpi_rank);
        MPI_Comm_size(MPI_COMM_WORLD, &mpi_procs);
        if (provided < MPI_THREAD_FUNNELED || mpi_procs < 2) {
            if (mpi_rank == 0) std::cerr << "MPI: potrzebne co najmniej 2 procesy (mpiexec -n 2 ...) i MPI_THREAD_FUNNELED\n";
            MPI_Finalize();
            return 1;
        }
#else
        std::cerr << "Program skompilowany bez MPI - skompiluj z /DUSE_MPI i msmpi.lib\n";
        return 1;
#endif
    }

    if (threads > 0) omp_set_num_threads(threads);
    // wersje sekwencyjne zawsze licza na jednym watku
    int used_threads = (alg == "seq" || alg == "qneh" || alg == "gpu") ? 1 : omp_get_max_threads();
    const bool uses_gpu = (alg == "gpu" || alg == "hybrid");
    if (uses_gpu) {
#ifndef USE_CUDA
        std::cerr << "Program skompilowany bez CUDA - skompiluj nvcc z -DUSE_CUDA i plikiem gpu_lb.cu\n";
        return 1;
#endif
        if (batch < 1) { std::cerr << "--batch musi byc >= 1\n"; return 1; }
    }

    Solver solver(file);
    if (!solver.loaded) {
        std::cerr << "Nie udalo sie wczytac pliku: " << file << "\n";
#ifdef USE_MPI
        if (alg == "mpi") MPI_Abort(MPI_COMM_WORLD, 1);
#endif
        return 1;
    }
    solver.set_verbose(verbose);
    solver.set_lb_mode(lb_mode);
    solver.set_ub_start(ub_start);
    solver.set_track_lb(!ub_log_file.empty());

#ifdef USE_CUDA
    if (uses_gpu) gpu_warmup();   // start CUDA poza pomiarem czasu
#endif
    solver.start_clock();
    auto start = std::chrono::high_resolution_clock::now();

    if (alg == "qneh")           solver.alg_QNEH();
    else if (alg == "seq")       solver.alg_BRANCH_AND_BOUND();
    else if (alg == "omp")       solver.alg_BRANCH_AND_BOUND_OMP(depth);
    else if (alg == "ws")        solver.alg_BRANCH_AND_BOUND_WS(depth);
    else if (alg == "mpi")       solver.alg_BRANCH_AND_BOUND_MPI(depth);
    else if (alg == "gpu")       solver.alg_BRANCH_AND_BOUND_GPU(batch);
    else if (alg == "hybrid")    solver.alg_BRANCH_AND_BOUND_HYBRID(depth, batch);

    auto end = std::chrono::high_resolution_clock::now();

#ifdef USE_MPI
    if (alg == "mpi") {
        MPI_Finalize();
        if (mpi_rank != 0) return 0;   // wykonawcy nic nie wypisuja - wynik ma koordynator
    }
#endif
    solver.finish();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    // czas znalezienia rozwiazania koncowego = czas ostatniej poprawy UB
    const auto &log = solver.get_ub_log();
    double t_best = log.empty() ? 0.0 : log.back().time_ms;

    bool seq_ok = solver.check_sequence();
    int cmax = solver.get_Cmax();
    int ub_lit = solver.get_UB_lit();
    bool matches_lit = (cmax == ub_lit);
    bool uses_depth = (alg == "omp" || alg == "ws" || alg == "mpi" || alg == "hybrid");

    // --- wynik na ekran ---
    std::cout << "Instancja: " << base_name(file) << " (" << solver.get_N() << "x" << solver.get_M() << ")"
              << " | Algorytm: " << alg;
    if (alg == "mpi") std::cout << " | Procesy: " << mpi_procs << " (koordynator + " << (mpi_procs - 1) << " wykonawcow)"
                                << " | Watki na wykonawce: " << used_threads;
    else if (alg == "gpu") std::cout << " | Karta: " << solver.get_gpu_device() << " | Paczka: " << batch;
    else if (alg == "hybrid") std::cout << " | Watki: " << used_threads << " | Karta: " << solver.get_gpu_device()
                                        << " | Paczka na watek: " << batch;
    else std::cout << " | Watki: " << used_threads;
    if (uses_depth) std::cout << " | Glebokosc podzialu: " << solver.get_split_depth();
    if (alg != "qneh") std::cout << " | LB: " << (lb_mode == 12 ? "LB1->LB2" : (lb_mode == 1 ? "LB1" : "LB2"));
    if (ub_start > 0) std::cout << " | Startowe UB: " << ub_start;
    std::cout << "\n";
    if (solver.get_ub_too_low())
        std::cout << "UWAGA: nie istnieje rozwiazanie z Cmax <= " << ub_start << " - podane UB jest mniejsze od optimum\n";
    solver.print_sequence();
    std::cout << "Cmax: " << cmax << "  (UB z QNEH: " << solver.get_qneh_Cmax()
              << ", UB z literatury: " << ub_lit << (matches_lit ? " - zgodne" : " - ROZNE") << ")\n";
    if (alg != "qneh") {
        std::cout << "Odwiedzone wezly: " << solver.get_visited();
        if (uses_depth) std::cout << " | Podproblemy: " << solver.get_subproblems();
        if (alg == "ws" || alg == "mpi" || alg == "hybrid") std::cout << " | Kradzieze: " << solver.get_steals();
        if (uses_gpu) std::cout << " | Wywolania GPU: " << solver.get_gpu_batches()
                                    << " | Wezly z LB2 na GPU: " << solver.get_gpu_nodes();
        std::cout << "\n";
        std::cout << "Poprawy UB: " << (log.size() - 1) << " | Ostatnia poprawa po: " << t_best << " ms\n";
    }
    if (!seq_ok) std::cout << "UWAGA: sekwencja nie zgadza sie z Cmax!\n";
    std::cout << "Czas wykonania algorytmu: " << ms << " ms\n";

    // --- CSV z wynikiem ---
    if (!csv_file.empty()) {
        bool header = file_is_empty(csv_file);
        std::ofstream csv(csv_file, std::ios::app);
        if (!csv) {
            std::cerr << "Nie mozna otworzyc pliku CSV: " << csv_file << "\n";
        } else {
            if (header) {
                csv << "instancja,n,m,algorytm,procesy,watki,glebokosc,paczka_gpu,lb,ub_start,czas_ms,czas_ostatniej_poprawy_ms,wezly,"
                       "podproblemy,kradzieze,cmax,ub_qneh,ub_literatura,zgodne_z_literatura,sekwencja_ok\n";
            }
            csv << base_name(file) << "," << solver.get_N() << "," << solver.get_M() << ","
                << alg << "," << mpi_procs << "," << used_threads << "," << (uses_depth ? solver.get_split_depth() : 0) << ","
                << (uses_gpu ? batch : 0) << ","
                << lb_mode << "," << ub_start << ","
                << ms << "," << t_best << "," << solver.get_visited() << ","
                << solver.get_subproblems() << "," << solver.get_steals() << ","
                << cmax << "," << solver.get_qneh_Cmax() << "," << ub_lit << ","
                << (matches_lit ? 1 : 0) << "," << (seq_ok ? 1 : 0) << "\n";
        }
    }

    // --- zbieznosc UB i LB w czasie ---
    if (!ub_log_file.empty()) {
        std::ofstream ubf(ub_log_file);
        if (!ubf) {
            std::cerr << "Nie mozna otworzyc pliku: " << ub_log_file << "\n";
        } else {
            ubf << "czas_ms,rodzaj,wartosc,watek\n";
            for (const auto &r : log) ubf << r.time_ms << ",UB," << r.value << "," << r.thread << "\n";
            for (const auto &r : solver.get_lb_log()) ubf << r.time_ms << ",LB," << r.value << "," << r.thread << "\n";
            ubf << ms << ",UB," << cmax << ",-1\n";   // koniec: optymalnosc udowodniona, LB = UB
            ubf << ms << ",LB," << cmax << ",-1\n";
        }
    }

    // --- harmonogram do wykresu Gantta ---
    if (!gantt_file.empty() && !solver.write_gantt(gantt_file))
        std::cerr << "Nie mozna zapisac pliku: " << gantt_file << "\n";

    // --- profil obciazenia watkow / procesow MPI ---
    if (!profile_file.empty()) {
        std::ofstream pf(profile_file);
        if (!pf) {
            std::cerr << "Nie mozna otworzyc pliku: " << profile_file << "\n";
        } else {
            pf << "wykonawca,start_ms,koniec_ms\n";
            for (const auto &r : solver.get_profile()) pf << r.worker << "," << r.start_ms << "," << r.end_ms << "\n";
        }
    }

    return seq_ok ? 0 : 2;
}
