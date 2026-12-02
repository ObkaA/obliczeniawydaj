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
#include <omp.h>
#include <deque>

/*PROCESS***************************************************************************************************/

/** 
 * Struktura do przedstawienia pojedyńczego zadania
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

/*CHILD_NODE**********************************************************************************************/

struct Child_node {
    int job;
    int lb;
};

struct BBNode {
    std::vector<int> used;
    std::vector<bool> is_used;
    std::vector<int> ft;
    int lb;
};

struct WorkDeque {
    std::deque<BBNode> q;
    omp_lock_t lock;

    WorkDeque() { omp_init_lock(&lock); }
    ~WorkDeque() { omp_destroy_lock(&lock); }
};

/*PROBLEM****************************************************************************************************/

/**
 * Klasa do przechowywania danych o wszystkiech zadania na wszystkich maszynach
 */
class Problem
{
protected:
    int N;
    int M;
    int seed = 0;
    int UB_lit = 0;
    int LB_lit = 0;
    std::vector<Process> times;
    std::vector<int> sequence;
    std::vector<std::vector<int>> tails;
    std::atomic<int> Cmax{INT_MAX};

    void odczytanie_pliku(std::string &name);
    int calculate_Cmax(std::vector <int> &seq) const;
public:
    Problem(std::string &data_file);
    void print_times() const;  
    void print_sequence() const;
    void print_Cmax() const;
    int get_Cmax() const { return Cmax.load(); }
};

/**
 * Inicjalizacja klasy na podstawie pliku wejściowego
 * data_file - plik wejściowy
 */
Problem::Problem(std::string &data_file)
{
    odczytanie_pliku(data_file);
    Cmax.store(calculate_Cmax(sequence));
    
    //ustawiamy ogonki 
    tails.assign(N, std::vector<int>(M, 0));
    for (int i = 0; i < N; i++) {
        for (int m = M - 2; m >= 0; m--) {
            tails[i][m] = tails[i][m + 1] + times[i].p[m + 1];
        }
    }
}

/**
 * Pobieranie danych z pliku
 * name - nazwa pliku
 */
void Problem::odczytanie_pliku(std::string &name){
    std::ifstream FILE(name);
    std::string line;

    //pomijamy pierwszy wiersz
    std::getline(FILE, line);
    FILE >> N >> M >> seed >> UB_lit >> LB_lit;

    //czyscimy drugi trzeci wiersz
    std::getline(FILE, line);
    std::getline(FILE, line);

    //przygotowanie wektora na dane wejsciowe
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

}

/**
 * Liczenie Cmax na podstawie czasów zakończenia
 * temp_sequence - tymczasowa kolejność
 * return - wartość tymczasowego Cmax
 */
int Problem::calculate_Cmax(std::vector <int> &seq) const {
    std::vector<int> finish_time(M,0);
    
    for(int job : seq){
        finish_time[0]+=times[job].p[0];
        for(int m=1; m<M; m++){
            finish_time[m]= std::max(finish_time[m-1],finish_time[m])+times[job].p[m];
        }
    }
    return finish_time[M-1];
}

/**
 * Wypisywanie tabeli z danymi
 */
void Problem::print_times() const{
    for(int i=0; i<N; i++){
        for(int j=0; j<M; j++){
            std::cout << times[sequence[i]].p[j] << " ";
        }
        std::cout<<"\n";
    }
}

/**
 * Wypisywanie sekwencji
 */
void Problem::print_sequence() const{
    std::cout<< "Sekwencja: ";
    for(int i=0; i<N; i++){
        std::cout<< sequence[i] << " ";
    }
    std::cout<<"\n";
}

/**
 * Wypisanie całkowitego czasu wykonania zadań
 */
void Problem::print_Cmax() const{
    std::cout<< "Cmax: " << Cmax.load() << "\n";
}

/*SOLVER*****************************************************************************************************/

/**
 * Klasa zawierająca algorytmy optymalizacji
 */
class Solver : public Problem
{
    std::vector<std::vector<std::vector<int>>> johnson_pairs;
    std::vector<int> qneh_order;
    long long visited_nodes = 0;

    void prepare_johnson();
    void update_finish_time(const std::vector<int> &parent_ft, int job, std::vector<int> &next_ft) const;
    void update_finish_time(std::vector<int> &ft, int job) const;
    int lb_bb(const std::vector<int> &ft, std::vector<int> &used, const std::vector<bool> &is_used_vec, int up);
    void bb(const std::vector<int> &ft, std::vector<int> &used, std::vector<bool> &is_used, std::atomic<int> &up);

    void generate_subproblems(int target_depth, const std::vector<int> &ft, std::vector<int> &used, std::vector<bool> &local_is_used,  std::vector<std::vector<int>> &subproblems, long long &prep_visited);
    void bb_omp(const std::vector<int> &ft, std::vector<int> &used, std::vector<bool> &local_is_used, long long &local_visited);
    
    public:
    Solver(std::string &data_file): Problem(data_file){};
    void alg_QNEH();
    void alg_BRANCH_AND_BOUND();
    void alg_BRANCH_AND_BOUND_OMP(int split_depth = 3);
    void alg_BRANCH_AND_BOUND_WS(int steal_depth = 6);

};

void Solver::prepare_johnson() {
    johnson_pairs.assign(M, std::vector<std::vector<int>>(M));
    for (int m1 = 0; m1 < M; m1++) {
        for (int m2 = m1 + 1; m2 < M; m2++) {
            std::vector<int> groupA, groupB;
            for (int j = 0; j < N; j++) {
                int mid = tails[j][m1] - tails[j][m2] - times[j].p[m2];
                int a = times[j].p[m1] + mid;
                int b = times[j].p[m2] + mid;
                if (a <= b) {
                    groupA.push_back(j);
                } else {
                    groupB.push_back(j);
                }
            }
            std::sort(groupA.begin(), groupA.end(), [&](int x, int y) {
                int ax = times[x].p[m1] + (tails[x][m1] - tails[x][m2] - times[x].p[m2]);
                int ay = times[y].p[m1] + (tails[y][m1] - tails[y][m2] - times[y].p[m2]);
                return ax < ay;
            });
            std::sort(groupB.begin(), groupB.end(), [&](int x, int y) {
                int bx = times[x].p[m2] + (tails[x][m1] - tails[x][m2] - times[x].p[m2]);
                int by = times[y].p[m2] + (tails[y][m1] - tails[y][m2] - times[y].p[m2]);
                return bx > by;
            });
            johnson_pairs[m1][m2] = groupA;
            johnson_pairs[m1][m2].insert(johnson_pairs[m1][m2].end(), groupB.begin(), groupB.end());
        }
    }
}
/**
 * Algorytm QNEH
 */
void Solver::alg_QNEH(){
    std::sort(sequence.begin(),sequence.end(),[&](int a, int b) {
        int sum_a=std::accumulate(times[a].p.begin(),times[a].p.end(),0);
        int sum_b=std::accumulate(times[b].p.begin(),times[b].p.end(),0);

        return sum_a > sum_b;
    });

    std::vector<int> temp_sequence;
    std::vector<std::vector<Elem_of_qneh_graph>> graph(M);
    
    for(int i=0; i<sequence.size(); i++){
        int best_Cmax=INT_MAX;
        int best_pos=0;

        std::vector<Elem_of_qneh_graph> temp_element(M);

        for(int k=0;k<M;k++){
            temp_element[k].duration=times[sequence[i]].p[k];
        }

        for(int j=0;j<=temp_sequence.size();j++){
            int temp_Cmax=0;
            
            for(int k=0; k<M; k++){
                int left_et= ((j!=0) ? graph[k][j-1].end_time : 0);
                int up_et= ((k!=0) ? temp_element[k-1].end_time : 0);
                temp_element[k].end_time= std::max(left_et,up_et)+temp_element[k].duration;

                int right_iet= ((j!=temp_sequence.size())?graph[k][j].inverse_end_time : 0);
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
            for(int j=best_pos; j<temp_sequence.size();j++){
                int left_et=(j!=0)?graph[k][j-1].end_time:0;
                int up_et=(k!=0)?graph[k-1][j].end_time:0;
                graph[k][j].end_time=std::max(left_et,up_et)+graph[k][j].duration;
            }
        }

        for(int k=M-1; k>=0; k--){
            for(int j=best_pos; j>=0;j--){
                int right_iet=(j!=(temp_sequence.size()-1))?graph[k][j+1].inverse_end_time:0;
                int down_iet=(k!=(M-1))?graph[k+1][j].inverse_end_time:0;
                graph[k][j].inverse_end_time=std::max(right_iet,down_iet)+graph[k][j].duration;
            }
        }
    }
    Cmax=graph[0][0].inverse_end_time;
    sequence=temp_sequence;
}

int Solver::lb_bb(const std::vector<int> &ft, std::vector<int> &used, const std::vector<bool> &is_used_vec, int up){
    int used_Cmax = ft[M-1];
    if ((int)used.size() == N || used_Cmax >= up) {
        return used_Cmax;
    }

    int lb = used_Cmax;

    for(int m=0; m<M; m++){
        int sum = ft[m];
        int min = INT_MAX;

        for (int job=0; job<N; job++) {
            if (!is_used_vec[job]) {
                sum += times[job].p[m];
                min = std::min(min, tails[job][m]);
            }
        }
        lb = std::max(lb, sum + min);
    }
    if (lb >= up) {
        return lb;
    }

    // 2. Pelne dwumaszynowe LB2 (wszystkie pary maszyn m1 < m2)
    for (int m1=0; m1<M; m1++) {
        for (int m2 = m1 + 1; m2 < M; m2++) {
            int t1 = ft[m1];
            int t2 = ft[m2];
            int min_tail = INT_MAX;

            for (int job : johnson_pairs[m1][m2]) {
                if (!is_used_vec[job]) {
                    int mid = tails[job][m1] - tails[job][m2] - times[job].p[m2];
                    t1 += times[job].p[m1];
                    t2 = std::max(t2, t1 + mid) + times[job].p[m2];
                    min_tail = std::min(min_tail, tails[job][m2]);
                }
            }
            lb = std::max(lb, t2 + min_tail);
            if (lb >= up) return lb;
        }
    }
    
    return lb;
}

void Solver::bb(const std::vector<int> &ft, std::vector<int> &used, std::vector<bool> &is_used, std::atomic<int> &up){
    visited_nodes++;

    if ((int)used.size() == N) {
        int used_Cmax = ft[M - 1];
        if(used_Cmax<up){
            up=used_Cmax;
            std::cout << "Nowe cmax" << up << "\n";
            sequence=used;
        }
        return;
    }

    std::vector<int> next_finish_time(M);
    std::vector<Child_node> children;

    for (int job : qneh_order) {
       if (!is_used[job]) {
            update_finish_time(ft, job, next_finish_time);
            is_used[job] = true;
            used.push_back(job);
            int lb=lb_bb(next_finish_time, used, is_used, up);

            if(lb < Cmax.load(std::memory_order_relaxed)){
                children.push_back({job, lb});
            }
            used.pop_back();
            is_used[job] = false;
        }
    }

    std::sort(children.begin(), children.end(), [](const Child_node &a, const Child_node &b) {
        return a.lb < b.lb; });

    for (const auto &child : children) {
        if (child.lb < Cmax.load(std::memory_order_relaxed)){
            is_used[child.job] = true;
            used.push_back(child.job);
            update_finish_time(ft, child.job,next_finish_time);
            bb(next_finish_time, used, is_used, up);
            used.pop_back();
            is_used[child.job] = false;
        }
    }

        //     is_used[job] = true;
        //     used.push_back(job);

        //     update_finish_time(ft, job, next_finish_time);
        //     int lb=lb_bb(next_finish_time, used, is_used, up);
        //     if(lb<up){
        //         bb(next_finish_time, used, is_used, up);
        //     }
        //     used.pop_back();
        //     is_used[job] = false;
        // }
    //}
}

/**
 * Algorytm Branch and bound
 */
void Solver::alg_BRANCH_AND_BOUND(){
    alg_QNEH();
    qneh_order = sequence;
    prepare_johnson();

    visited_nodes = 0;
    std::vector<bool> is_used(N, false);

    std::vector<int> used_processes;
    used_processes.reserve(N);

    std::vector<int> init_finish_time(M, 0);

    bb(init_finish_time, used_processes, is_used, Cmax);
    std::cout << "Odwiedzone wezly: " << visited_nodes << "\n";
}

void Solver::update_finish_time(const std::vector<int> &parent_ft, int job, std::vector<int> &next_ft) const {
    next_ft[0] = parent_ft[0] + times[job].p[0];
    for(int m=1; m<M; m++){
        next_ft[m] = std::max(next_ft[m-1], parent_ft[m])+times[job].p[m];
    }
}

void Solver::update_finish_time(std::vector<int> &ft, int job) const {
    ft[0] += times[job].p[0];
    for (int m = 1; m < M; m++) {
        ft[m] = std::max(ft[m - 1], ft[m]) + times[job].p[m];
    }
}

void Solver::generate_subproblems(int target_depth, const std::vector<int> &ft, std::vector<int> &used, std::vector<bool> &local_is_used, std::vector<std::vector<int>> &subproblems, long long &prep_visited) {
    prep_visited++;
    if ((int)used.size() == target_depth || (int)used.size() == N) {
        subproblems.push_back(used);
        return;
    }

    std::vector<int> next_finish_time(M);

    for (int job : qneh_order) {
        if (!local_is_used[job]) {
            local_is_used[job] = true;
            used.push_back(job);

            int current_up = Cmax.load(std::memory_order_relaxed);
            update_finish_time(ft, job, next_finish_time);
            int lb = lb_bb(next_finish_time, used, local_is_used, current_up);
            if (lb < current_up) {
                generate_subproblems(target_depth, next_finish_time, used, local_is_used, subproblems, prep_visited);
            }

            used.pop_back();
            local_is_used[job] = false;
        }
    }
}

void Solver::bb_omp(const std::vector<int> &ft, std::vector<int> &used, std::vector<bool> &local_is_used, long long &local_visited) {
    local_visited++;
    int current_up = Cmax.load(std::memory_order_relaxed);

    if ((int)used.size() == N) {
        int used_Cmax = ft[M - 1];
        if (used_Cmax < current_up) {
            #pragma omp critical
            {
                if (used_Cmax < Cmax.load(std::memory_order_relaxed)) {
                    Cmax.store(used_Cmax, std::memory_order_relaxed);
                    sequence = used;
                    std::cout << "Nowe cmax: " << used_Cmax << "\n";
                }
            }
        }
        return;
    }

    std::vector<Child_node> children;
    children.reserve(N - used.size());
    std::vector<int> next_finish_time(M);

    for (int job : qneh_order) {
        if (!local_is_used[job]) {
            local_is_used[job] = true;
            used.push_back(job);

            current_up = Cmax.load(std::memory_order_relaxed);
            update_finish_time(ft, job, next_finish_time);
            int lb = lb_bb(next_finish_time, used, local_is_used, current_up);
            if (lb < current_up) {
                children.push_back({job, lb});
            }

            used.pop_back();
            local_is_used[job] = false;
        }
    }

    std::sort(children.begin(), children.end(), [](const Child_node &a, const Child_node &b) {
        return a.lb < b.lb;
    });

    for (const auto &child : children) {
        if (child.lb < Cmax.load(std::memory_order_relaxed)) {
            local_is_used[child.job] = true;
            used.push_back(child.job);
            bb_omp(next_finish_time, used, local_is_used, local_visited);
            used.pop_back();
            local_is_used[child.job] = false;
        }
    }
}

void Solver::alg_BRANCH_AND_BOUND_OMP(int split_depth) {
    alg_QNEH();
    qneh_order = sequence;
    prepare_johnson();

    long long total_visited = 0;
    std::vector<std::vector<int>> subproblems;
    std::vector<int> init_used;
    std::vector<bool> init_is_used(N, false);
    std::vector<int> init_finish_time(M, 0);

    generate_subproblems(std::min(split_depth, N), init_finish_time, init_used, init_is_used, subproblems, total_visited);

    #pragma omp parallel reduction(+:total_visited)
    {
        long long local_visited = 0;
        std::vector<bool> local_is_used(N, false);
        std::vector<int> local_finish_time(M, 0);
        std::vector<int> local_used;
        local_used.reserve(N);

        #pragma omp for schedule(dynamic, 1)
        for (int i = 0; i < (int)subproblems.size(); i++) {
            local_used = subproblems[i];
            std::fill(local_is_used.begin(), local_is_used.end(), false);
            std::fill(local_finish_time.begin(), local_finish_time.end(), 0);
            for (int job : local_used) {
                local_is_used[job] = true;
                update_finish_time(local_finish_time, job);
            }

            int current_up = Cmax.load(std::memory_order_relaxed);
            if (lb_bb(local_finish_time, local_used, local_is_used, current_up) < current_up) {
                bb_omp(local_finish_time, local_used, local_is_used, local_visited);
            }
        }

        total_visited += local_visited;
    }

    std::cout << "Watki OpenMP: " << omp_get_max_threads()
              << " | Podproblemy: " << subproblems.size()
              << " | Odwiedzone wezly: " << total_visited << "\n";
}

void Solver::alg_BRANCH_AND_BOUND_WS(int split_depth) {
    alg_QNEH();
    qneh_order = sequence;
    prepare_johnson();

    long long total_visited = 0;
    std::vector<std::vector<int>> subproblems;
    std::vector<int> init_used;
    std::vector<bool> init_is_used(N, false);
    std::vector<int> init_ft(M, 0);

    generate_subproblems(std::min(split_depth, N), init_ft, init_used, init_is_used, subproblems, total_visited);

    int num_threads = omp_get_max_threads();
    std::vector<WorkDeque> queues(num_threads);

    // Rozdajemy wygenerowane podproblemy po rowno do prywatnych kolejek watkow
    for (int i = 0; i < (int)subproblems.size(); i++) {
        BBNode node;
        node.used = std::move(subproblems[i]);
        node.is_used.assign(N, false);
        node.ft.assign(M, 0);
        for (int job : node.used) {
            node.is_used[job] = true;
            update_finish_time(node.ft, job);
        }
        node.lb = lb_bb(node.ft, node.used, node.is_used, Cmax.load(std::memory_order_relaxed));
        queues[i % num_threads].q.push_back(std::move(node));
    }

    #pragma omp parallel reduction(+:total_visited)
    {
        int tid = omp_get_thread_num();
        long long local_visited = 0;

        while (true) {
            BBNode node;
            bool has_work = false;

            // Wlasna kolejka
            omp_set_lock(&queues[tid].lock);
            if (!queues[tid].q.empty()) {
                node = std::move(queues[tid].q.front());
                queues[tid].q.pop_front();
                has_work = true;
            }
            omp_unset_lock(&queues[tid].lock);

            // Work-stealing 
            if (!has_work) {
                for (int step = 1; step < num_threads; step++) {
                    int victim = (tid + step) % num_threads;
                    if (omp_test_lock(&queues[victim].lock)) {
                        if (!queues[victim].q.empty()) {
                            node = std::move(queues[victim].q.back());
                            queues[victim].q.pop_back();
                            has_work = true;
                        }
                        omp_unset_lock(&queues[victim].lock);
                        if (has_work) break;
                    }
                }
            }

            if (!has_work) break; 

            int current_up = Cmax.load(std::memory_order_relaxed);
            if (node.lb < current_up) {
                bb_omp(node.ft, node.used, node.is_used, local_visited);
            }
        }

        total_visited += local_visited;
    }

    std::cout << "Watki OpenMP (WS): " << num_threads
              << " | Podproblemy: " << subproblems.size()
              << " | Odwiedzone wezly: " << total_visited << "\n";
}

/*MAIN*******************************************************************************************************/

int main() {
    std::string file = "dane/tai20_10_0";
    Solver solver(file);

    auto start = std::chrono::high_resolution_clock::now();
    //solver.alg_QNEH();
    //solver.alg_BRANCH_AND_BOUND();
    solver.alg_BRANCH_AND_BOUND_OMP(3);
    //solver.alg_BRANCH_AND_BOUND_WS(3);

    auto end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> duration = end - start;

    //solver.print_times();
    solver.print_sequence();
    solver.print_Cmax();

    std::cout << "Czas wykonania algorytmu: " << duration.count() << " ms" << std::endl;
    
    return 0;
}