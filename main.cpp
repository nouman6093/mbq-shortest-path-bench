#include "queues.hpp"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <thread>
#include <vector>

struct Edge {
    uint32_t to;
    uint32_t weight;
};

using Graph = std::vector<std::vector<Edge>>;

Graph generate_rmat_like_graph(uint32_t num_nodes, uint32_t avg_deg, uint32_t seed = 42) {
    Graph g(num_nodes);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> weight_dist(1, 20);
    std::uniform_real_distribution<double> u01(0.0, 1.0);

    size_t total_edges = static_cast<size_t>(num_nodes) * avg_deg;
    for (size_t e = 0; e < total_edges; ++e) {
        uint32_t u = static_cast<uint32_t>(num_nodes * std::pow(u01(rng), 1.6));
        uint32_t v = static_cast<uint32_t>(num_nodes * std::pow(u01(rng), 1.6));
        if (u >= num_nodes) u = num_nodes - 1;
        if (v >= num_nodes) v = num_nodes - 1;
        if (u != v) g[u].push_back({v, weight_dist(rng)});
    }
    return g;
}

struct BenchResult {
    double elapsed_ms;
    uint64_t total_pops;
    uint64_t wasted_pops;
    uint64_t checksum;
};

template <typename QueueType>
BenchResult run_sssp(const Graph& g, uint32_t num_threads) {
    const uint32_t n = static_cast<uint32_t>(g.size());
    constexpr uint32_t INF = std::numeric_limits<uint32_t>::max();
    std::vector<std::atomic<uint32_t>> dist(n);
    for (uint32_t i = 0; i < n; ++i) dist[i].store(INF, std::memory_order_relaxed);

    QueueType pq(num_threads);
    dist[0].store(0, std::memory_order_relaxed);
    pq.push({0, 0});

    std::atomic<uint64_t> active_workers{0};
    std::atomic<uint64_t> total_pops{0};
    std::atomic<uint64_t> wasted_pops{0};
    std::atomic<bool> start_flag{false};

    std::vector<std::thread> workers;
    workers.reserve(num_threads);

    for (uint32_t t = 0; t < num_threads; ++t) {
        workers.emplace_back([&]() {
            while (!start_flag.load(std::memory_order_acquire)) {}
            uint64_t local_pops = 0;
            uint64_t local_wasted = 0;

            for (;;) {
                Task cur;
                if (pq.try_pop(cur)) {
                    active_workers.fetch_add(1, std::memory_order_acq_rel);
                    ++local_pops;

                    uint32_t best = dist[cur.node].load(std::memory_order_acquire);
                    if (cur.dist > best) {
                        ++local_wasted;
                    } else {
                        for (const auto& edge : g[cur.node]) {
                            uint32_t nd = cur.dist + edge.weight;
                            uint32_t old = dist[edge.to].load(std::memory_order_relaxed);
                            while (nd < old && !dist[edge.to].compare_exchange_weak(
                                old, nd, std::memory_order_release, std::memory_order_relaxed)) {}
                            if (nd < old) {
                                pq.push({nd, edge.to});
                            }
                        }
                    }
                    active_workers.fetch_sub(1, std::memory_order_acq_rel);
                } else {
                    if (pq.empty() && active_workers.load(std::memory_order_acquire) == 0) {
                        if (pq.empty() && active_workers.load(std::memory_order_acquire) == 0) break;
                    }
                    std::this_thread::yield();
                }
            }
            total_pops.fetch_add(local_pops, std::memory_order_relaxed);
            wasted_pops.fetch_add(local_wasted, std::memory_order_relaxed);
        });
    }

    auto t0 = std::chrono::steady_clock::now();
    start_flag.store(true, std::memory_order_release);
    for (auto& w : workers) w.join();
    auto t1 = std::chrono::steady_clock::now();

    uint64_t sum = 0;
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t d = dist[i].load(std::memory_order_relaxed);
        if (d != INF) sum += d;
    }
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return {ms, total_pops.load(), wasted_pops.load(), sum};
}

int main() {
    constexpr uint32_t N = 250000;
    constexpr uint32_t DEG = 16;
    std::cout << "Generating skewed graph (N=" << N << ", E~" << (N * DEG) << ")...\n";
    Graph g = generate_rmat_like_graph(N, DEG);

    auto ref = run_sssp<MutexPQ>(g, 1);
    std::cout << "Ground-truth distance checksum: " << ref.checksum << "\n\n";
    std::cout << "Queue,Threads,Time_ms,Speedup_vs_1T,Total_Pops,Stale_Pop_Pct\n";

    for (uint32_t threads : {1u, 2u, 4u, 8u}) {
        auto r_mtx = run_sssp<MutexPQ>(g, threads);
        double sp_mtx = ref.elapsed_ms / r_mtx.elapsed_ms;
        double stale_mtx = 100.0 * r_mtx.wasted_pops / std::max<uint64_t>(1, r_mtx.total_pops);
        std::printf("MutexPQ,%u,%.2f,%.2fx,%llu,%.2f%%\n",
                    threads, r_mtx.elapsed_ms, sp_mtx,
                    (unsigned long long)r_mtx.total_pops, stale_mtx);

        auto r_mq = run_sssp<MultiQueue>(g, threads);
        double sp_mq = ref.elapsed_ms / r_mq.elapsed_ms;
        double stale_mq = 100.0 * r_mq.wasted_pops / std::max<uint64_t>(1, r_mq.total_pops);
        std::printf("MultiQueue,%u,%.2f,%.2fx,%llu,%.2f%%\n",
                    threads, r_mq.elapsed_ms, sp_mq,
                    (unsigned long long)r_mq.total_pops, stale_mq);

        auto r_mbq = run_sssp<MultiBucketQueue>(g, threads);
        double sp_mbq = ref.elapsed_ms / r_mbq.elapsed_ms;
        double stale_mbq = 100.0 * r_mbq.wasted_pops / std::max<uint64_t>(1, r_mbq.total_pops);
        std::printf("MultiBucketQueue,%u,%.2f,%.2fx,%llu,%.2f%%\n",
                    threads, r_mbq.elapsed_ms, sp_mbq,
                    (unsigned long long)r_mbq.total_pops, stale_mbq);
    }
    return 0;
}