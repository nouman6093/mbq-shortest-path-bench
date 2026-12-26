#pragma once
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <limits>
#include <mutex>
#include <queue>
#include <random>
#include <vector>

struct Task {
    uint32_t dist;
    uint32_t node;
    bool operator>(const Task& o) const noexcept { return dist > o.dist; }
};

class MutexPQ {
    std::mutex mtx_;
    std::priority_queue<Task, std::vector<Task>, std::greater<Task>> pq_;
    std::atomic<size_t> approx_size_{0};
public:
    explicit MutexPQ(size_t) {}
    void push(Task t) {
        std::lock_guard<std::mutex> lk(mtx_);
        pq_.push(t);
        approx_size_.fetch_add(1, std::memory_order_relaxed);
    }
    bool try_pop(Task& out) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (pq_.empty()) return false;
        out = pq_.top();
        pq_.pop();
        approx_size_.fetch_sub(1, std::memory_order_relaxed);
        return true;
    }
    bool empty() const noexcept { return approx_size_.load(std::memory_order_acquire) == 0; }
};

class MultiQueue {
    struct alignas(64) Shard {
        std::mutex mtx;
        std::priority_queue<Task, std::vector<Task>, std::greater<Task>> pq;
        std::atomic<uint32_t> min_hint{std::numeric_limits<uint32_t>::max()};
    };
    std::vector<Shard> shards_;
    std::atomic<size_t> approx_size_{0};

    static uint32_t rng() {
        thread_local std::mt19937 gen(std::random_device{}());
        return gen();
    }
public:
    explicit MultiQueue(size_t threads) : shards_(std::max<size_t>(2, threads * 2)) {}

    void push(Task t) {
        size_t n = shards_.size();
        for (;;) {
            size_t idx = rng() % n;
            if (shards_[idx].mtx.try_lock()) {
                std::lock_guard<std::mutex> lk(shards_[idx].mtx, std::adopt_lock);
                shards_[idx].pq.push(t);
                shards_[idx].min_hint.store(shards_[idx].pq.top().dist, std::memory_order_relaxed);
                approx_size_.fetch_add(1, std::memory_order_relaxed);
                return;
            }
        }
    }

    bool try_pop(Task& out) {
        size_t n = shards_.size();
        for (int attempt = 0; attempt < 8; ++attempt) {
            size_t a = rng() % n;
            size_t b = rng() % n;
            if (a == b) b = (a + 1) % n;
            uint32_t ma = shards_[a].min_hint.load(std::memory_order_relaxed);
            uint32_t mb = shards_[b].min_hint.load(std::memory_order_relaxed);
            size_t first = (ma <= mb) ? a : b;
            size_t second = (first == a) ? b : a;

            for (size_t target : {first, second}) {
                if (shards_[target].mtx.try_lock()) {
                    std::lock_guard<std::mutex> lk(shards_[target].mtx, std::adopt_lock);
                    if (!shards_[target].pq.empty()) {
                        out = shards_[target].pq.top();
                        shards_[target].pq.pop();
                        uint32_t next_min = shards_[target].pq.empty()
                            ? std::numeric_limits<uint32_t>::max()
                            : shards_[target].pq.top().dist;
                        shards_[target].min_hint.store(next_min, std::memory_order_relaxed);
                        approx_size_.fetch_sub(1, std::memory_order_relaxed);
                        return true;
                    }
                }
            }
        }
        return false;
    }
    bool empty() const noexcept { return approx_size_.load(std::memory_order_acquire) == 0; }
};

class MultiBucketQueue {
    static constexpr size_t NUM_BUCKETS = 2048;
    static constexpr uint32_t BUCKET_WIDTH = 4;

    struct alignas(64) Bucket {
        std::mutex mtx;
        std::vector<Task> items;
        std::atomic<uint32_t> count{0};
    };

    std::vector<Bucket> buckets_;
    alignas(64) std::atomic<size_t> min_bucket_{0};
    alignas(64) std::atomic<size_t> approx_size_{0};

public:
    explicit MultiBucketQueue(size_t) : buckets_(NUM_BUCKETS) {}

    void push(Task t) {
        size_t b = (t.dist / BUCKET_WIDTH) % NUM_BUCKETS;
        {
            std::lock_guard<std::mutex> lk(buckets_[b].mtx);
            buckets_[b].items.push_back(t);
            buckets_[b].count.fetch_add(1, std::memory_order_release);
        }
        size_t b_abs = t.dist / BUCKET_WIDTH;
        size_t cur = min_bucket_.load(std::memory_order_relaxed);
        while (b_abs < cur && !min_bucket_.compare_exchange_weak(cur, b_abs, std::memory_order_relaxed)) {}
        approx_size_.fetch_add(1, std::memory_order_relaxed);
    }

    bool try_pop(Task& out) {
        size_t start = min_bucket_.load(std::memory_order_acquire);
        for (size_t offset = 0; offset < NUM_BUCKETS; ++offset) {
            size_t b_abs = start + offset;
            size_t b = b_abs % NUM_BUCKETS;
            if (buckets_[b].count.load(std::memory_order_acquire) == 0) {
                if (offset == 0) {
                    size_t expected = b_abs;
                    min_bucket_.compare_exchange_weak(expected, b_abs + 1, std::memory_order_relaxed);
                }
                continue;
            }
            if (buckets_[b].mtx.try_lock()) {
                std::lock_guard<std::mutex> lk(buckets_[b].mtx, std::adopt_lock);
                if (!buckets_[b].items.empty()) {
                    out = buckets_[b].items.back();
                    buckets_[b].items.pop_back();
                    buckets_[b].count.fetch_sub(1, std::memory_order_release);
                    approx_size_.fetch_sub(1, std::memory_order_relaxed);
                    return true;
                }
            }
        }
        return false;
    }
    bool empty() const noexcept { return approx_size_.load(std::memory_order_acquire) == 0; }
};