// Test instalacji MS-MPI: kazdy proces wypisuje swoj numer, liczbe procesow i nazwe komputera.
// Kompilacja i uruchomienie - patrz instrukcja w rozmowie.
#include <cstdio>
#include <mpi.h>
#include <omp.h>

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0, size = 0, len = 0;
    char name[MPI_MAX_PROCESSOR_NAME];
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    MPI_Get_processor_name(name, &len);

    // prosta komunikacja: suma numerow wszystkich procesow trafia do procesu 0
    int sum = 0;
    MPI_Reduce(&rank, &sum, 1, MPI_INT, MPI_SUM, 0, MPI_COMM_WORLD);

    printf("Proces %d z %d na komputerze %s (watki OpenMP: %d)\n", rank, size, name, omp_get_max_threads());
    if (rank == 0) {
        printf("Suma numerow procesow: %d (oczekiwane: %d) -> %s\n", sum, size * (size - 1) / 2,
               sum == size * (size - 1) / 2 ? "OK" : "BLAD");
    }

    MPI_Finalize();
    return 0;
}
