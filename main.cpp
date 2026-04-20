#include <iostream>
#include <vector>
#include <iomanip>  // For display formatting
#include <cmath>    // For fabs() in verification
#include <ctime>    // For srand()
#include <omp.h>    // OpenMP header
#include <limits>   // Required for input validation
#include <cstdlib>  // Required for system("cls")

// --- OPTIMIZATION 1: Flattened Memory Structure ---
// Instead of vector<vector<double>>, we use a single long vector.
// This improves "Spatial Locality" and reduces cache misses.
using Matrix = std::vector<double>;
using Vector = std::vector<double>;

// Helper function to map 2D (row, col) to 1D index
// usage: A[idx(row, col, N)]
inline int idx(int row, int col, int N) {
    return row * N + col;
}

// --- Utility & Solver Functions ---

void initializeSystem(Matrix& A, Vector& b, int N) {
    // Resize to N*N for the flattened matrix
    A.resize(N * N);
    b.resize(N);

    // Fill with random values
    for (int i = 0; i < N; ++i) {
        for (int j = 0; j < N; ++j) {
            // Use 1D index mapping
            A[idx(i, j, N)] = (static_cast<double>(rand()) / RAND_MAX) * 10.0 + 1.0;
        }
        b[i] = (static_cast<double>(rand()) / RAND_MAX) * 10.0;
    }
}

bool verifySolution(const Matrix& A, const Vector& b, const Vector& x_sol, int N) {
    const double tolerance = 1e-6;
    for (int i = 0; i < N; ++i) {
        double sum_ax = 0.0;
        for (int j = 0; j < N; ++j) {
            // Use 1D index mapping
            sum_ax += A[idx(i, j, N)] * x_sol[j];
        }

        if (std::fabs(sum_ax - b[i]) > tolerance) {
            return false;
        }
    }
    return true;
}

Vector serialGaussianElimination(Matrix A, Vector b, int N) {
    // 1. Forward Elimination --- O(n^3) part
    for (int k = 0; k < N - 1; ++k) {
        for (int i = k + 1; i < N; ++i) {
            // OPTIMIZATION: Access memory linearly
            const double factor = A[idx(i, k, N)] / A[idx(k, k, N)];
            for (int j = k; j < N; ++j) {
                A[idx(i, j, N)] -= factor * A[idx(k, j, N)];
            }
            b[i] -= factor * b[k];
        }
    }

    // 2. Back Substitution --- O(n^2) part
    Vector x(N);
    for (int i = N - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < N; ++j) {
            sum += A[idx(i, j, N)] * x[j];
        }
        x[i] = (b[i] - sum) / A[idx(i, i, N)];
    }
    return x;
}

Vector parallelGaussianElimination(Matrix A, Vector b, int N) {
    // 1. Forward Elimination (Parallelized) 
    for (int k = 0; k < N - 1; ++k) {
        // The i-loop is parallelized. 
        // With 1D vector, this is now much more cache-friendly for threads.
#pragma omp parallel for schedule(static)
        for (int i = k + 1; i < N; ++i) {
            const double factor = A[idx(i, k, N)] / A[idx(k, k, N)];
            for (int j = k; j < N; ++j) {
                A[idx(i, j, N)] -= factor * A[idx(k, j, N)];
            }
            b[i] -= factor * b[k];
        }
    }

    // 2. Back Substitution (Serial)
    Vector x(N);
    for (int i = N - 1; i >= 0; --i) {
        double sum = 0.0;
        for (int j = i + 1; j < N; ++j) {
            sum += A[idx(i, j, N)] * x[j];
        }
        x[i] = (b[i] - sum) / A[idx(i, i, N)];
    }
    return x;
}

// --- Main Function ---

int main() {
    srand(static_cast<unsigned int>(time(nullptr)));
    bool restart = true;

    do {
        // 1. Main Screen
        system("cls");
        std::cout << "===================================\n";
        std::cout << "   AMCS2103 Gaussian Elimination\n";
        std::cout << "===================================\n\n";

        std::cout << "            OOOOOOOOO            \n";
        std::cout << "         OOO         OOO         \n";
        std::cout << "       OO     XX XX     OO       \n";
        std::cout << "     OO    XXXXX XXXXX    OO     \n";
        std::cout << "    O    XXX  XX XX  XXX    O    \n";
        std::cout << "   O   XXX    XX XX    XXX   O   \n";
        std::cout << "   O  XX         XX      XX  O   \n";
        std::cout << "  O   X          XX           O  \n";
        std::cout << "  O  X           XXXXXXX      O  \n";
        std::cout << "  O  X           XXXXXXX      O  \n";
        std::cout << "  O  X           XXXXXXX      O  \n";
        std::cout << "  O   X    XXXXX XX           O  \n";
        std::cout << "   O  XX      XX XX      XX  O   \n";
        std::cout << "   O   XXX    XX XX    XXX   O   \n";
        std::cout << "    O    XXX  XX XX  XXX    O    \n";
        std::cout << "     OO    XXXXX XXXXX    OO     \n";
        std::cout << "       OO     XX XX     OO       \n";
        std::cout << "         OOO         OOO         \n";
        std::cout << "            OOOOOOOOO            \n\n\n\n";

        std::cout << "  Press ENTER to Start...";
        std::cin.get();

        // 2. Prompt user for matrix size
        system("cls");
        int N = 0;
        while (true) {
            std::cout << "\nPlease enter the matrix size (N x N): ";
            std::cin >> N;
            if (std::cin.fail() || N <= 0) {
                std::cin.clear();
                std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                std::cout << "Invalid input.\n";
            }
            else {
                std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');
                break;
            }
        }

        // --- OPTIMIZATION 2: THE WARM-UP PHASE ---
        // We run this AFTER input but BEFORE the benchmark starts.
        // This ensures the CPU is at Max Frequency for the Serial run.
        std::cout << "\n[System] Warming up CPU cores (2.0s)..." << std::flush;
        double warm_start = omp_get_wtime();
        while (omp_get_wtime() - warm_start < 2.0) {
#pragma omp parallel for
            for (int i = 0; i < 5000; i++) {
                double dummy = std::sqrt(i * 3.14159);      // Heavy FP math
                if (dummy < 0) std::cout << "";             // Prevent compiler optimization
            }
        }
        std::cout << " Done! CPU is hot.\n" << std::endl;
        // ----------------------------------------

        std::vector<int> thread_counts = { 1, 2, 4, 8, 16 };

        std::cout << std::fixed << std::setprecision(6);
        std::cout << "Starting Benchmark...\n";
        std::cout << "=======================================" << std::endl;
        std::cout << "System Size (N): " << N << "x" << N << std::endl;
        std::cout << "Max Threads: " << omp_get_max_threads() << std::endl;
        std::cout << "--------------------------------------------------------------------------" << std::endl;
        std::cout << "Solver" << std::setw(10) << "Threads" << std::setw(15) << "Time (s)" << std::setw(15) << "Speedup" << std::setw(15) << "Efficiency" << std::setw(12) << "Verified" << std::endl;
        std::cout << "--------------------------------------------------------------------------" << std::endl;

        // Initialize Original System
        Matrix A_orig;
        Vector b_orig;
        initializeSystem(A_orig, b_orig, N); // Removed unused x_solution param

        // Run Serial Baseline (Ts)
        double time_serial = 0.0;
        bool serial_verified = false;
        {
            Matrix A_copy = A_orig;
            Vector b_copy = b_orig;
            double start_time = omp_get_wtime();
            Vector x_serial = serialGaussianElimination(A_copy, b_copy, N);
            double end_time = omp_get_wtime();
            time_serial = end_time - start_time;
            serial_verified = verifySolution(A_orig, b_orig, x_serial, N);

            std::cout << "Serial" << std::setw(10) << "1" << std::setw(15) << time_serial << std::setw(15) << "1.00x" << std::setw(15) << "1.00" << std::setw(12) << (serial_verified ? "Yes" : "NO!") << std::endl;
        }

        if (!serial_verified) {
            std::cerr << "ERROR: Serial implementation is incorrect. Halting benchmark." << std::endl;
        }
        else {
            // Run Parallel Versions (Tp)
            for (int p : thread_counts) {
                omp_set_num_threads(p);
                Matrix A_copy = A_orig;
                Vector b_copy = b_orig;
                double start_time = omp_get_wtime();
                Vector x_parallel = parallelGaussianElimination(A_copy, b_copy, N);
                double end_time = omp_get_wtime();
                double time_parallel = end_time - start_time;
                bool parallel_verified = verifySolution(A_orig, b_orig, x_parallel, N);

                double speedup = time_serial / time_parallel;
                double efficiency = speedup / p;

                std::cout << "Parallel" << std::setw(8) << p << std::setw(15) << time_parallel << std::setw(14) << speedup << "x" << std::setw(15) << efficiency << std::setw(12) << (parallel_verified ? "Yes" : "NO!") << std::endl;
            }
        }
        std::cout << "--------------------------------------------------------------------------" << std::endl;

        std::cout << "\nBenchmark complete. Would you like to restart? (y/n): ";
        char choice;
        std::cin >> choice;
        std::cin.ignore(std::numeric_limits<std::streamsize>::max(), '\n');

        if (choice == 'n' || choice == 'N') {
            restart = false;
        }

    } while (restart);

    std::cout << "\nExiting program. Goodbye!\n";
    return 0;
}