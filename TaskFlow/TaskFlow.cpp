// Task 2: optimizing programs with parallelism using Taskflow (C++)
//
// Build (Visual Studio 2019/2022, Release x64):
//   - Taskflow 3.x (e.g. tag v3.11.0): C++ Language Standard = ISO C++17
//   - Taskflow master (4.x):           C++ Language Standard = ISO C++20
//   - Additional Include Directories = <folder that contains the "taskflow" directory>
//
// Run:  tf_lab.exe [N]       N = matrix size for demo 2 (default 1500)
//
// Demos:
//   1. Task graph with dependencies + condition task (loop inside the graph) + DOT dump
//   2. Matrix multiplication: sequential vs std::thread vs Taskflow, scaling by threads
//   3. Parallel reduction (transform_reduce): sequential vs Taskflow
//   4. Parallel sort: std::sort vs Taskflow sort
//   5. Irregular recursive task: Fibonacci with subflows (sequential vs Taskflow)

#include <taskflow/taskflow.hpp>
#include <taskflow/algorithm/for_each.hpp>
#include <taskflow/algorithm/reduce.hpp>
#include <taskflow/algorithm/sort.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;

// ---------------------------------------------------------------- utilities

static std::mutex g_io;

static void say(const std::string& s) {
    std::lock_guard<std::mutex> lock(g_io);
    std::cout << "  " << s << "  [thread " << std::this_thread::get_id() << "]\n";
}

static double ms_since(clk::time_point t0) {
    return std::chrono::duration<double, std::milli>(clk::now() - t0).count();
}

// Runs f() `reps` times and returns the BEST time in milliseconds
// (the minimum is the least affected by OS noise).
template <class F>
static double measure(F&& f, int reps = 3) {
    double best = 1e300;
    for (int r = 0; r < reps; ++r) {
        auto t0 = clk::now();
        f();
        best = std::min(best, ms_since(t0));
    }
    return best;
}

static void print_header(const std::string& title) {
    std::cout << "\n==================== " << title << " ====================\n";
}

// ------------------------------------------------- demo 1: graph + condition

static void demo_graph() {
    print_header("Demo 1: task graph");

    tf::Executor executor(4);
    tf::Taskflow flow("pipeline_demo");

    auto nap = [] { std::this_thread::sleep_for(std::chrono::milliseconds(100)); };

    tf::Task A = flow.emplace([&] { say("A: load data");   nap(); });
    tf::Task B = flow.emplace([&] { say("B: compute sum"); nap(); });
    tf::Task C = flow.emplace([&] { say("C: compute max"); nap(); });
    tf::Task D = flow.emplace([&] { say("D: merge B and C"); nap(); });
    tf::Task E = flow.emplace([&] { say("E: write report"); nap(); });
    A.name("A"); B.name("B"); C.name("C"); D.name("D"); E.name("E");

    A.precede(B, C);   // B and C start after A, and can run in parallel
    D.succeed(B, C);   // D waits for both B and C
    D.precede(E);

    auto t0 = clk::now();
    executor.run(flow).wait();
    std::cout << "  graph time: " << std::fixed << std::setprecision(0) << ms_since(t0)
        << " ms (5 tasks x 100 ms; sequential would be ~500 ms)\n";

    std::cout << "\n  DOT description of the graph (paste into https://dreampuf.github.io/GraphvizOnline):\n";
    flow.dump(std::cout);

    // Condition task: a loop inside the graph (body runs 3 times)
    std::cout << "\n  Condition task (loop of 3 iterations):\n";
    tf::Taskflow loop("loop_demo");
    int counter = 0;
    tf::Task init = loop.emplace([&] { counter = 0; say("init"); }).name("init");
    tf::Task body = loop.emplace([&] { ++counter; say("body, iteration " + std::to_string(counter)); }).name("body");
    tf::Task cond = loop.emplace([&]() -> int { return counter < 3 ? 0 : 1; }).name("cond");
    tf::Task done = loop.emplace([&] { say("done"); }).name("done");
    init.precede(body);
    body.precede(cond);
    cond.precede(body, done);  // returned 0 -> body (loop again), 1 -> done
    executor.run(loop).wait();
}

// ----------------------------------------------- demo 2: matrix multiplication

using Mat = std::vector<double>;

// C[i,*] = A[i,*] * B   (i-k-j order: cache friendly, used in ALL versions)
static void mm_row(const Mat& A, const Mat& B, Mat& C, int n, int i) {
    double* c = &C[static_cast<size_t>(i) * n];
    std::fill(c, c + n, 0.0);
    for (int k = 0; k < n; ++k) {
        const double a = A[static_cast<size_t>(i) * n + k];
        const double* b = &B[static_cast<size_t>(k) * n];
        for (int j = 0; j < n; ++j) c[j] += a * b[j];
    }
}

static void mm_seq(const Mat& A, const Mat& B, Mat& C, int n) {
    for (int i = 0; i < n; ++i) mm_row(A, B, C, n, i);
}

static void mm_range(const Mat& A, const Mat& B, Mat& C, int n, int r0, int r1) {
    for (int i = r0; i < r1; ++i) mm_row(A, B, C, n, i);
}

// Baseline "standard" parallel version: manual std::thread, rows split into blocks
static void mm_threads(const Mat& A, const Mat& B, Mat& C, int n, unsigned nt) {
    std::vector<std::thread> pool;
    const int chunk = (n + static_cast<int>(nt) - 1) / static_cast<int>(nt);
    for (unsigned t = 0; t < nt; ++t) {
        int r0 = static_cast<int>(t) * chunk;
        int r1 = std::min(n, r0 + chunk);
        if (r0 >= r1) break;
        pool.emplace_back(mm_range, std::cref(A), std::cref(B), std::ref(C), n, r0, r1);
    }
    for (auto& th : pool) th.join();
}

static double max_diff(const Mat& X, const Mat& Y) {
    double d = 0.0;
    for (size_t i = 0; i < X.size(); ++i) d = std::max(d, std::fabs(X[i] - Y[i]));
    return d;
}

static void demo_matrix(int n) {
    print_header("Demo 2: matrix multiplication, N = " + std::to_string(n));

    std::mt19937 gen(42);
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    Mat A(static_cast<size_t>(n) * n), B(A.size()), Cref(A.size()), C(A.size());
    for (auto& x : A) x = dist(gen);
    for (auto& x : B) x = dist(gen);

    const double t_seq = measure([&] { mm_seq(A, B, Cref, n); });
    std::cout << "  sequential: " << std::fixed << std::setprecision(1) << t_seq << " ms\n\n";

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    std::vector<unsigned> counts;
    for (unsigned c : {1u, 2u, 4u, 8u, 16u})
        if (c <= hw) counts.push_back(c);
    if (std::find(counts.begin(), counts.end(), hw) == counts.end()) counts.push_back(hw);

    std::cout << std::setw(8) << "threads" << std::setw(14) << "std::thread" << std::setw(12) << "Taskflow"
        << std::setw(12) << "speedup" << std::setw(12) << "effic." << std::setw(12) << "max|diff|\n";

    for (unsigned nt : counts) {
        // std::thread version
        const double t_thr = measure([&] { mm_threads(A, B, C, n, nt); });

        // Taskflow version: the graph is built once, executor with nt workers
        tf::Executor executor(nt);
        tf::Taskflow flow;
        flow.for_each_index(0, n, 1, [&](int i) { mm_row(A, B, C, n, i); });
        const double t_tf = measure([&] { executor.run(flow).wait(); });

        const double diff = max_diff(Cref, C);  // correctness check of the last (Taskflow) result
        const double speedup = t_seq / t_tf;
        std::cout << std::setw(8) << nt << std::setw(14) << t_thr << std::setw(12) << t_tf
            << std::setw(12) << std::setprecision(2) << speedup
            << std::setw(12) << speedup / nt
            << std::setw(12) << std::scientific << std::setprecision(1) << diff << std::fixed
            << std::setprecision(1) << "\n";
    }
    std::cout << "  (speedup = T_seq / T_Taskflow, efficiency = speedup / threads)\n";
}

// ----------------------------------------------------- demo 3: parallel reduce

static void demo_reduce(size_t m) {
    print_header("Demo 3: transform_reduce, M = " + std::to_string(m));

    std::vector<double> data(m);
    for (size_t i = 0; i < m; ++i) data[i] = 1.0 + 0.001 * static_cast<double>(i % 100000);
    auto f = [](double x) { return std::sin(x) * std::sqrt(x); };

    double seq_result = 0.0;
    const double t_seq = measure([&] {
        double s = 0.0;
        for (double x : data) s += f(x);
        seq_result = s;
        });

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    tf::Executor executor(hw);
    tf::Taskflow flow;
    double par_result = 0.0;
    flow.transform_reduce(data.begin(), data.end(), par_result, std::plus<double>(), f);
    const double t_tf = measure([&] {
        par_result = 0.0;  // transform_reduce accumulates onto the initial value
        executor.run(flow).wait();
        });

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  sequential: " << t_seq << " ms, Taskflow (" << hw << " threads): " << t_tf
        << " ms, speedup " << std::setprecision(2) << t_seq / t_tf << "\n";
    std::cout << std::setprecision(6) << "  results: " << seq_result << " vs " << par_result
        << "  (relative diff " << std::scientific << std::fabs(seq_result - par_result) / std::fabs(seq_result)
        << std::fixed << ")\n";
}

// ----------------------------------------------------------- demo 4: sorting

static void demo_sort(size_t m) {
    print_header("Demo 4: sorting, M = " + std::to_string(m));

    std::mt19937 gen(7);
    std::vector<int> orig(m);
    for (auto& x : orig) x = static_cast<int>(gen());
    std::vector<int> work(m);

    auto run_timed = [&](auto&& sorter) {
        double best = 1e300;
        for (int r = 0; r < 3; ++r) {
            std::copy(orig.begin(), orig.end(), work.begin());  // same storage, iterators stay valid
            auto t0 = clk::now();
            sorter();
            best = std::min(best, ms_since(t0));
        }
        return best;
        };

    const double t_std = run_timed([&] { std::sort(work.begin(), work.end()); });
    std::vector<int> expected = work;

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    tf::Executor executor(hw);
    tf::Taskflow flow;
    flow.sort(work.begin(), work.end());
    const double t_tf = run_timed([&] { executor.run(flow).wait(); });

    // Taskflow's own sort on ONE thread: separates the effect of the algorithm
    // (Taskflow uses a different sorting algorithm than std::sort) from real parallelism.
    tf::Executor executor1(1);
    tf::Taskflow flow1;
    flow1.sort(work.begin(), work.end());
    const double t_tf1 = run_timed([&] { executor1.run(flow1).wait(); });

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "  std::sort: " << t_std << " ms, Taskflow sort (1 thread): " << t_tf1
        << " ms, Taskflow sort (" << hw << " threads): " << t_tf << " ms\n";
    std::cout << "  speedup vs std::sort: " << std::setprecision(2) << t_std / t_tf
        << ", speedup vs Taskflow 1 thread: " << t_tf1 / t_tf << "\n";
    std::cout << "  correct: " << (work == expected ? "yes" : "NO") << "\n";
}

// ---------------------------------------------- demo 5: irregular (Fibonacci)

static long long fib_seq(int n) { return n < 2 ? n : fib_seq(n - 1) + fib_seq(n - 2); }

// Recursive subflow; below the cutoff the work is done sequentially,
// otherwise task overhead would dominate.
static void fib_tf(int n, long long& res, tf::Subflow& sf, int cutoff) {
    if (n <= cutoff) {
        res = fib_seq(n);
        return;
    }
    long long a = 0, b = 0;
    sf.emplace([&, n](tf::Subflow& s) { fib_tf(n - 1, a, s, cutoff); });
    sf.emplace([&, n](tf::Subflow& s) { fib_tf(n - 2, b, s, cutoff); });
    sf.join();
    res = a + b;
}

static void demo_fib(int n_in) {
    // Reading n through a volatile stops the optimizer from computing fib(40) at compile
    // time (which made the sequential baseline show 0.0 ms in Release).
    volatile int n_volatile = n_in;
    const int n = n_volatile;
    print_header("Demo 5: recursive Fibonacci with subflows, n = " + std::to_string(n));

    long long r_seq = 0;
    // The call must not be loop-invariant, otherwise the optimizer may compute it once
    // outside the timed region: the argument depends on a volatile read on every repetition.
    volatile int zero = 0;
    const double t_seq = measure([&] { r_seq = fib_seq(n + zero); }, 2);
    std::cout << std::fixed << std::setprecision(1) << "  sequential: " << t_seq << " ms (fib = " << r_seq << ")\n";

    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    tf::Executor executor(hw);
    // Small cutoffs create millions of tiny tasks and very deep nested joins on worker
    // threads (default 1 MB stack on Windows) -> stack overflow. Keep cutoffs large.
    for (int cutoff : {25, 28, 30}) {
        long long r = 0;
        tf::Taskflow flow;
        flow.emplace([&](tf::Subflow& sf) { fib_tf(n, r, sf, cutoff); });
        const double t = measure([&] { executor.run(flow).wait(); }, 2);
        std::cout << "  Taskflow, cutoff " << std::setw(2) << cutoff << ": " << std::setw(9) << t
            << " ms, speedup " << std::setprecision(2) << t_seq / t << std::setprecision(1)
            << ", correct: " << (r == r_seq ? "yes" : "NO") << "\n";
    }
}

// ---------------------------------------------------------------------- main

int main(int argc, char** argv) {
    const int n = (argc > 1) ? std::max(64, std::atoi(argv[1])) : 1500;

    std::cout << "Hardware threads: " << std::thread::hardware_concurrency() << "\n";

    demo_graph();
    demo_matrix(n);
    demo_reduce(20'000'000);
    demo_sort(5'000'000);
    demo_fib(40);

    std::cout << "\nDone.\n";
    return 0;
}