#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace munch {

/**
 * Non-root POSIX worker pool with dynamic CPU affinity masking tailored for the
 * Snapdragon 870 (SM8250-AC) 1+3+4 Kryo 585 topology:
 *   - 0xF0: Prime (7) + Gold (4-6)  [avoids Silver stalls during decode]
 *   - 0x70: Gold only (4-6)         [sustained thermals]
 *   - 0xFF: All 8 cores (0-7)       [heavy prefill when cool]
 *   - 0x0F: Silver cluster (0-3)    [low power]
 */
class AffinityPool {
public:
    explicit AffinityPool(int num_workers = 4, uint64_t core_mask = 0xF0ULL)
        : active_mask_(core_mask == 0 ? 0xFFULL : core_mask) {
        resize(num_workers);
    }

    ~AffinityPool() {
        stop();
    }

    AffinityPool(const AffinityPool&) = delete;
    AffinityPool& operator=(const AffinityPool&) = delete;

    void set_affinity_mask(uint64_t mask) {
        const uint64_t normalized = (mask == 0) ? 0xFFULL : mask;
        active_mask_.store(normalized, std::memory_order_release);
        mask_generation_.fetch_add(1, std::memory_order_release);
        apply_current_thread_affinity(normalized);
        std::lock_guard<std::mutex> lock(mutex_);
        cv_work_.notify_all();
    }

    uint64_t affinity_mask() const {
        return active_mask_.load(std::memory_order_acquire);
    }

    int worker_count() const {
        return static_cast<int>(workers_.size());
    }

    void resize(int num_workers) {
        const int clamped = (num_workers < 1) ? 1 : ((num_workers > 16) ? 16 : num_workers);
        if (static_cast<int>(workers_.size()) == clamped) return;
        stop();
        stop_requested_.store(false, std::memory_order_release);
        workers_.reserve(clamped);
        for (int i = 0; i < clamped; ++i) {
            workers_.emplace_back([this, i]() { worker_loop(i); });
        }
    }

    void parallel_for(int count, const std::function<void(int start, int end, int tid)>& fn) {
        if (count <= 0) return;
        const int n_threads = static_cast<int>(workers_.size());
        if (n_threads <= 1 || count < 2) {
            fn(0, count, 0);
            return;
        }
        {
            std::lock_guard<std::mutex> lock(mutex_);
            current_task_ = &fn;
            current_count_ = count;
            remaining_.store(n_threads, std::memory_order_release);
            job_epoch_.fetch_add(1, std::memory_order_release);
        }
        cv_work_.notify_all();
        {
            std::unique_lock<std::mutex> lock(mutex_);
            cv_done_.wait(lock, [this]() { return remaining_.load(std::memory_order_acquire) == 0; });
            current_task_ = nullptr;
        }
    }

    static bool apply_current_thread_affinity(uint64_t mask) {
#if defined(__linux__) || defined(__ANDROID__)
        cpu_set_t set;
        CPU_ZERO(&set);
        int bit_count = 0;
        for (int cpu = 0; cpu < 64; ++cpu) {
            if ((mask >> cpu) & 1ULL) {
                CPU_SET(cpu, &set);
                ++bit_count;
            }
        }
        if (bit_count == 0) return false;
        return sched_setaffinity(0, sizeof(cpu_set_t), &set) == 0;
#else
        (void)mask;
        return false;
#endif
    }

private:
    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_requested_.store(true, std::memory_order_release);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
    }

    void worker_loop(int tid) {
        uint64_t applied_gen = 0;
        uint64_t seen_epoch = 0;
        while (true) {
            const uint64_t cur_gen = mask_generation_.load(std::memory_order_acquire);
            if (cur_gen != applied_gen) {
                apply_current_thread_affinity(active_mask_.load(std::memory_order_acquire));
                applied_gen = cur_gen;
            }
            const std::function<void(int, int, int)>* task = nullptr;
            int total = 0;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_work_.wait(lock, [this, seen_epoch, applied_gen]() {
                    return stop_requested_.load(std::memory_order_acquire) ||
                           job_epoch_.load(std::memory_order_acquire) != seen_epoch ||
                           mask_generation_.load(std::memory_order_acquire) != applied_gen;
                });
                if (stop_requested_.load(std::memory_order_acquire)) {
                    return;
                }
                const uint64_t next_epoch = job_epoch_.load(std::memory_order_acquire);
                if (next_epoch == seen_epoch) {
                    continue;
                }
                seen_epoch = next_epoch;
                task = current_task_;
                total = current_count_;
            }
            if (task && total > 0) {
                const int n_threads = static_cast<int>(workers_.size());
                const int chunk = (total + n_threads - 1) / n_threads;
                const int start = tid * chunk;
                const int end = (start + chunk > total) ? total : (start + chunk);
                if (start < end) {
                    (*task)(start, end, tid);
                }
            }
            if (remaining_.fetch_sub(1, std::memory_order_acq_rel) == 1) {
                std::lock_guard<std::mutex> lock(mutex_);
                cv_done_.notify_all();
            }
        }
    }

    std::atomic<uint64_t> active_mask_{0xF0ULL};
    std::atomic<uint64_t> mask_generation_{1};
    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<int> remaining_{0};
    std::atomic<bool> stop_requested_{false};

    std::mutex mutex_;
    std::condition_variable cv_work_;
    std::condition_variable cv_done_;
    const std::function<void(int, int, int)>* current_task_{nullptr};
    int current_count_{0};
    std::vector<std::thread> workers_;
};

} // namespace munch
