#include <iostream>
#include <fstream>
#include <sstream>
#include <vector>
#include <string>
#include <algorithm>
#include <random>
#include <climits>
#include <chrono>
#include <numeric>
#include <atomic>
#include <deque>
#include <thread>
#include <cstdlib>
#include <omp.h>

/*
 * Uzycie:
 *   bb.exe <plik_instancji> <algorytm> [watki] [opcje]
 *
 * Algorytmy:
 *   qneh       - sama heurystyka QNEH
 *   seq        - sekwencyjny B&B (DFS)
 *   omp        - OpenMP, statyczny podzial na podproblemy + schedule(dynamic)
 *   ws_static  - prywatne kolejki wypelnione raz na starcie, kradziez tylko poczatkowych podproblemow
 *   ws         - work stealing: wlasna kolejka (LIFO), kradziez najplytszych wezlow innym watkom
 *
 * Opcje:
 *   --depth D        glebokosc podzialu dla omp i ws_static (domyslnie 3)
 *   --csv PLIK       dopisz wiersz z wynikiem do pliku CSV (naglowek dodawany do pustego pliku)
 *   --ub-log PLIK    zapisz kazda poprawe UB (czas, wartosc) do pliku CSV - do wykresu zbieznosci
 *   --verbose        wypisuj kazda poprawe UB na ekran (poza pomiarem czasu nie ma to wplywu na wynik,
 *                    ale samo wypisywanie wydluza obliczenia - do pomiarow nie uzywac)
 *
 * Przyklady:
 *   bb.exe dane\tai20_10_0 seq
 *   bb.exe dane\tai20_10_0 ws 8 --csv wyniki.csv
 *   bb.exe dane\tai20_10_0 omp 4 --depth 4 --ub-log ub_omp4.csv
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
    bool operator>(const Process& other) const {return this->p>other.p;};
    bool operator<(const Process& other) const {return this->p<other.p;};
    void add_time(int _p){p.push_back(_p);};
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
    std::vector<int> used;
    std::vector<char> is_used;
    std::vector<int> ft;
    int lb;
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

    void init(int N, int M) {
        ft.assign(N + 1, std::vector<int>(M, 0));
        children.assign(N + 1, std::vector<Child_node>());
        for (auto &c : children) c.reserve(N);
        is_used.assign(N, 0);
        used.assign(N, -1);
        tmp_ft.assign(M, 0);
        tmin.assign(M, 0);
        st.R.assign(M, 0); st.min1.assign(M, 0); st.min2.assign(M, 0); st.arg1.assign(M, -1);
        int K = M * (M - 1) / 2;
        st.cj.assign(K * N, 0); st.ca.assign(K * N, 0); st.cb.assign(K * N, 0); st.cl.assign(K * N, 0);
    }
};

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
    long long visited_nodes = 0;
    long long steals = 0;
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
    int lb_child(const int *ft, const char *parent_is_used, int remaining, LBStats &s, int job, int up, int *tmin) const;
    int lb_node(Workspace &w, int depth);
    void expand(const int *ft, const char *is_used, int depth, Workspace &w, std::vector<Child_node> &out, bool sort_children);
    void load_node(Workspace &w, const std::vector<int> &prefix) const;
    void try_update_UB(int value, const std::vector<int> &seq);   // bezpieczne watkowo
    double elapsed_ms() const;

    void bb(int depth, Workspace &w, long long &visited);
    void generate_subproblems(int target_depth, int depth, Workspace &w,
                              std::vector<std::vector<int>> &subproblems, long long &prep_visited);

public:
    Solver(const std::string &data_file): Problem(data_file){};
    void set_verbose(bool v) { verbose = v; }
    void start_clock() { t_start = std::chrono::high_resolution_clock::now(); }

    void alg_QNEH();
    void alg_BRANCH_AND_BOUND();
    void alg_BRANCH_AND_BOUND_OMP(int split_depth = 3);
    void alg_BRANCH_AND_BOUND_WS_STATIC(int split_depth = 3);
    void alg_BRANCH_AND_BOUND_WS();

    long long get_visited() const { return visited_nodes; }
    long long get_steals() const { return steals; }
    long long get_subproblems() const { return subproblem_count; }
    int get_qneh_Cmax() const { return qneh_Cmax; }
    const std::vector<UBRecord>& get_ub_log() const { return ub_log; }
};

double Solver::elapsed_ms() const {
    return std::chrono::duration<double, std::milli>(std::chrono::high_resolution_clock::now() - t_start).count();
}

/**
 * Zapis nowego najlepszego rozwiazania. Wywolywane rzadko, wiec sekcja krytyczna nie spowalnia obliczen.
 */
void Solver::try_update_UB(int value, const std::vector<int> &seq) {
    if (value >= Cmax.load(std::memory_order_relaxed)) return;
    #pragma omp critical(ub_update)
    {
        if (value < Cmax.load(std::memory_order_relaxed)) {
            Cmax.store(value, std::memory_order_relaxed);
            sequence = seq;
            UBRecord r{elapsed_ms(), value, omp_get_thread_num()};
            ub_log.push_back(r);
            if (verbose) std::cout << "Nowe UB: " << value << "  (" << r.time_ms << " ms)\n";
        }
    }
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
    prepare_flat_data();
    prepare_johnson();
    visited_nodes = 0;
    steals = 0;
    subproblem_count = 0;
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
 *
 * ft             - czasy zakonczenia wezla
 * parent_is_used - zadania zaplanowane u rodzica (bez 'job'); s musi byc policzone z tej samej tablicy
 * remaining      - liczba niezaplanowanych zadan w wezle
 * s              - dane rodzica (node_stats), job - zadanie dodane wzgledem rodzica (-1: wezel bez rodzica)
 * up        - aktualne UB; gdy oszacowanie osiagnie up, liczenie konczy sie wczesniej (wezel i tak odpada)
 */
int Solver::lb_child(const int *ft, const char *parent_is_used, int remaining, LBStats &s, int job, int up, int *tmin) const {
    int lb = ft[M - 1];
    if (remaining == 0 || lb >= up) return lb;

    // 1. LB1 - jednomaszynowe
    for (int m = 0; m < M; m++) {
        int r = s.R[m];
        int t = s.min1[m];
        if (job >= 0) {
            r -= P[job * M + m];
            if (s.arg1[m] == job) t = s.min2[m];
        }
        tmin[m] = t;
        lb = std::max(lb, ft[m] + r + t);
    }
    if (lb >= up) return lb;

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
                    Cmax.load(std::memory_order_relaxed), w.tmin.data());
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
        int up = Cmax.load(std::memory_order_relaxed);
        int lb = lb_child(w.tmp_ft.data(), is_used, remaining, w.st, job, up, w.tmin.data());
        if (lb < up) out.push_back({job, lb});
    }

    if (sort_children) {
        std::stable_sort(out.begin(), out.end(), [](const Child_node &a, const Child_node &b) {
            return a.lb < b.lb;
        });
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

/*B&B - REKURENCYJNY DFS (wspolny dla seq, omp i ws_static)************************************************/

/**
 * Wezel na glebokosci depth jest w buforach w (ft[depth], is_used, used[0..depth-1]).
 */
void Solver::bb(int depth, Workspace &w, long long &visited) {
    visited++;
    const int *ft = w.ft[depth].data();

    if (depth == N) {
        try_update_UB(ft[M - 1], w.used);
        return;
    }

    std::vector<Child_node> &children = w.children[depth];
    expand(ft, w.is_used.data(), depth, w, children, true);

    for (const auto &child : children) {
        if (child.lb < Cmax.load(std::memory_order_relaxed)) {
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

/*OPENMP - PODZIAL STATYCZNY + schedule(dynamic)*********************************************************/

void Solver::alg_BRANCH_AND_BOUND_OMP(int split_depth) {
    prepare();

    long long total_visited = 0;
    std::vector<std::vector<int>> subproblems;
    {
        Workspace w;
        w.init(N, M);
        generate_subproblems(std::min(split_depth, N), 0, w, subproblems, total_visited);
    }
    subproblem_count = (long long)subproblems.size();

    #pragma omp parallel reduction(+:total_visited)
    {
        Workspace w;
        w.init(N, M);
        long long local_visited = 0;

        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < (int)subproblems.size(); i++) {
            load_node(w, subproblems[i]);
            int depth = (int)subproblems[i].size();
            if (lb_node(w, depth) < Cmax.load(std::memory_order_relaxed)) {
                bb(depth, w, local_visited);
            }
        }

        total_visited += local_visited;
    }

    visited_nodes = total_visited;
}

/*WS_STATIC - KOLEJKI WYPELNIANE RAZ, KRADZIEZ POCZATKOWYCH PODPROBLEMOW*********************************/

void Solver::alg_BRANCH_AND_BOUND_WS_STATIC(int split_depth) {
    prepare();

    long long total_visited = 0;
    std::vector<std::vector<int>> subproblems;
    {
        Workspace w;
        w.init(N, M);
        generate_subproblems(std::min(split_depth, N), 0, w, subproblems, total_visited);
    }
    subproblem_count = (long long)subproblems.size();

    int num_threads = omp_get_max_threads();
    std::vector<WorkDeque> queues(num_threads);
    std::vector<long long> stolen(num_threads, 0);

    // podproblemy rozdawane po rowno do prywatnych kolejek watkow (kolejka trzyma poczatek permutacji)
    for (int i = 0; i < (int)subproblems.size(); i++) {
        BBNode node;
        node.used = std::move(subproblems[i]);
        queues[i % num_threads].q.push_back(std::move(node));
    }

    #pragma omp parallel num_threads(num_threads) reduction(+:total_visited)
    {
        int tid = omp_get_thread_num();
        long long local_visited = 0;
        Workspace w;
        w.init(N, M);

        while (true) {
            BBNode node;
            bool has_work = false;

            omp_set_lock(&queues[tid].lock);
            if (!queues[tid].q.empty()) {
                node = std::move(queues[tid].q.front());
                queues[tid].q.pop_front();
                has_work = true;
            }
            omp_unset_lock(&queues[tid].lock);

            // kradziez z innych kolejek (nowa praca nigdy nie jest do nich dokladana)
            if (!has_work) {
                for (int step = 1; step < num_threads && !has_work; step++) {
                    int victim = (tid + step) % num_threads;
                    omp_set_lock(&queues[victim].lock);
                    if (!queues[victim].q.empty()) {
                        node = std::move(queues[victim].q.back());
                        queues[victim].q.pop_back();
                        has_work = true;
                    }
                    omp_unset_lock(&queues[victim].lock);
                }
                if (has_work) stolen[tid]++;
            }

            if (!has_work) break;   // wszystkie kolejki puste - konczymy

            load_node(w, node.used);
            int depth = (int)node.used.size();
            if (lb_node(w, depth) < Cmax.load(std::memory_order_relaxed)) {
                bb(depth, w, local_visited);
            }
        }

        total_visited += local_visited;
    }

    visited_nodes = total_visited;
    for (auto s : stolen) steals += s;
}

/*WS - PRAWDZIWY WORK STEALING*****************************************************************************/

void Solver::alg_BRANCH_AND_BOUND_WS() {
    prepare();

    int num_threads = omp_get_max_threads();
    std::vector<WorkDeque> queues(num_threads);
    std::atomic<long long> pending{1};   // wezly w kolejkach + wezly w trakcie przetwarzania
    long long total_visited = 0;
    std::vector<long long> stolen(num_threads, 0);

    BBNode root;
    root.is_used.assign(N, 0);
    root.ft.assign(M, 0);
    root.lb = 0;
    queues[0].q.push_back(std::move(root));

    #pragma omp parallel num_threads(num_threads) reduction(+:total_visited)
    {
        int tid = omp_get_thread_num();
        long long local_visited = 0;
        Workspace w;
        w.init(N, M);
        std::vector<Child_node> children;
        children.reserve(N);
        std::mt19937 rng(tid + 1);

        while (true) {
            BBNode node;
            bool has_work = false;

            // 1. Wlasna kolejka: zdejmujemy z TYLU (LIFO = DFS, najglebszy wezel)
            omp_set_lock(&queues[tid].lock);
            if (!queues[tid].q.empty()) {
                node = std::move(queues[tid].q.back());
                queues[tid].q.pop_back();
                has_work = true;
            }
            omp_unset_lock(&queues[tid].lock);

            // 2. Kradziez: losowa ofiara, bierzemy z PRZODU (najplytszy wezel = najwieksze poddrzewo)
            if (!has_work) {
                if (pending.load() == 0) break;          // nigdzie nie ma juz pracy -> koniec
                int start = (int)(rng() % num_threads);
                for (int s = 0; s < num_threads && !has_work; s++) {
                    int victim = (start + s) % num_threads;
                    if (victim == tid) continue;
                    omp_set_lock(&queues[victim].lock);
                    if (!queues[victim].q.empty()) {
                        node = std::move(queues[victim].q.front());
                        queues[victim].q.pop_front();
                        has_work = true;
                    }
                    omp_unset_lock(&queues[victim].lock);
                }
                if (!has_work) { std::this_thread::yield(); continue; }  // ktos jeszcze liczy - czekamy
                stolen[tid]++;
            }

            // 3. Przetworzenie wezla (wezel odciety po zdjeciu z kolejki nie jest liczony jako odwiedzony)
            if (node.lb < Cmax.load(std::memory_order_relaxed)) {
                local_visited++;
                int depth = (int)node.used.size();
                if (depth == N) {
                    try_update_UB(node.ft[M - 1], node.used);
                } else {
                    expand(node.ft.data(), node.is_used.data(), depth, w, children, true);
                    // wkladamy od najgorszego, wiec najlepsze dziecko laduje na wierzchu stosu (LIFO)
                    std::reverse(children.begin(), children.end());

                    pending.fetch_add((long long)children.size());   // PRZED zdjeciem rodzica
                    omp_set_lock(&queues[tid].lock);
                    for (const auto &ch : children) {
                        BBNode c;
                        c.used.reserve(depth + 1);
                        c.used = node.used;        c.used.push_back(ch.job);
                        c.is_used = node.is_used;  c.is_used[ch.job] = 1;
                        c.ft.resize(M);
                        update_finish_time(node.ft.data(), ch.job, c.ft.data());
                        c.lb = ch.lb;
                        queues[tid].q.push_back(std::move(c));
                    }
                    omp_unset_lock(&queues[tid].lock);
                }
            }
            pending.fetch_sub(1);   // rodzic przetworzony
        }
        total_visited += local_visited;
    }

    visited_nodes = total_visited;
    for (auto s : stolen) steals += s;
}

/*MAIN*******************************************************************************************************/

static void print_usage() {
    std::cout <<
        "Uzycie: bb.exe <plik_instancji> <algorytm> [watki] [opcje]\n"
        "  algorytm:  qneh | seq | omp | ws_static | ws\n"
        "  watki:     liczba watkow OpenMP (domyslnie: wszystkie rdzenie logiczne)\n"
        "  opcje:     --depth D       glebokosc podzialu dla omp i ws_static (domyslnie 3)\n"
        "             --csv PLIK      dopisz wynik do pliku CSV\n"
        "             --ub-log PLIK   zapisz kolejne poprawy UB do pliku CSV\n"
        "             --verbose       wypisuj poprawy UB na ekran\n"
        "Przyklad:    bb.exe dane\\tai20_10_0 ws 8 --csv wyniki.csv\n";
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
    int depth = 3;
    std::string csv_file, ub_log_file;
    bool verbose = false;

    for (int i = 3; i < argc; i++) {
        std::string a = argv[i];
        if (a == "--depth" && i + 1 < argc)        depth = std::atoi(argv[++i]);
        else if (a == "--csv" && i + 1 < argc)     csv_file = argv[++i];
        else if (a == "--ub-log" && i + 1 < argc)  ub_log_file = argv[++i];
        else if (a == "--verbose")                 verbose = true;
        else if (i == 3 && !a.empty() && a[0] != '-') threads = std::atoi(a.c_str());
        else { std::cerr << "Nieznany argument: " << a << "\n"; print_usage(); return 1; }
    }

    if (alg != "qneh" && alg != "seq" && alg != "omp" && alg != "ws_static" && alg != "ws") {
        std::cerr << "Nieznany algorytm: " << alg << "\n";
        print_usage();
        return 1;
    }

    if (threads > 0) omp_set_num_threads(threads);
    // wersje sekwencyjne zawsze licza na jednym watku
    int used_threads = (alg == "seq" || alg == "qneh") ? 1 : omp_get_max_threads();

    Solver solver(file);
    if (!solver.loaded) {
        std::cerr << "Nie udalo sie wczytac pliku: " << file << "\n";
        return 1;
    }
    solver.set_verbose(verbose);

    solver.start_clock();
    auto start = std::chrono::high_resolution_clock::now();

    if (alg == "qneh")           solver.alg_QNEH();
    else if (alg == "seq")       solver.alg_BRANCH_AND_BOUND();
    else if (alg == "omp")       solver.alg_BRANCH_AND_BOUND_OMP(depth);
    else if (alg == "ws_static") solver.alg_BRANCH_AND_BOUND_WS_STATIC(depth);
    else if (alg == "ws")        solver.alg_BRANCH_AND_BOUND_WS();

    auto end = std::chrono::high_resolution_clock::now();
    double ms = std::chrono::duration<double, std::milli>(end - start).count();

    // czas znalezienia rozwiazania koncowego = czas ostatniej poprawy UB
    const auto &log = solver.get_ub_log();
    double t_best = log.empty() ? 0.0 : log.back().time_ms;

    bool seq_ok = solver.check_sequence();
    int cmax = solver.get_Cmax();
    int ub_lit = solver.get_UB_lit();
    bool matches_lit = (cmax == ub_lit);
    bool uses_depth = (alg == "omp" || alg == "ws_static");

    // --- wynik na ekran ---
    std::cout << "Instancja: " << base_name(file) << " (" << solver.get_N() << "x" << solver.get_M() << ")"
              << " | Algorytm: " << alg << " | Watki: " << used_threads;
    if (uses_depth) std::cout << " | Glebokosc podzialu: " << depth;
    std::cout << "\n";
    solver.print_sequence();
    std::cout << "Cmax: " << cmax << "  (UB z QNEH: " << solver.get_qneh_Cmax()
              << ", UB z literatury: " << ub_lit << (matches_lit ? " - zgodne" : " - ROZNE") << ")\n";
    if (alg != "qneh") {
        std::cout << "Odwiedzone wezly: " << solver.get_visited();
        if (uses_depth) std::cout << " | Podproblemy: " << solver.get_subproblems();
        if (alg == "ws" || alg == "ws_static") std::cout << " | Kradzieze: " << solver.get_steals();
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
                csv << "instancja,n,m,algorytm,watki,glebokosc,czas_ms,czas_ostatniej_poprawy_ms,wezly,"
                       "podproblemy,kradzieze,cmax,ub_qneh,ub_literatura,zgodne_z_literatura,sekwencja_ok\n";
            }
            csv << base_name(file) << "," << solver.get_N() << "," << solver.get_M() << ","
                << alg << "," << used_threads << "," << (uses_depth ? depth : 0) << ","
                << ms << "," << t_best << "," << solver.get_visited() << ","
                << solver.get_subproblems() << "," << solver.get_steals() << ","
                << cmax << "," << solver.get_qneh_Cmax() << "," << ub_lit << ","
                << (matches_lit ? 1 : 0) << "," << (seq_ok ? 1 : 0) << "\n";
        }
    }

    // --- log zbieznosci UB ---
    if (!ub_log_file.empty()) {
        std::ofstream ubf(ub_log_file);
        if (!ubf) {
            std::cerr << "Nie mozna otworzyc pliku: " << ub_log_file << "\n";
        } else {
            ubf << "czas_ms,ub,watek\n";
            for (const auto &r : log) ubf << r.time_ms << "," << r.value << "," << r.thread << "\n";
            ubf << ms << "," << cmax << ",-1\n";   // punkt koncowy: koniec dowodu optymalnosci
        }
    }

    return seq_ok ? 0 : 2;
}
