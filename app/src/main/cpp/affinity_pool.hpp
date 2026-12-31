#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__) || defined(__ANDROID__)
#include <pthread.h>
#include <sched.h>
#include <unistd.h>
#endif

namespace munch {

inline void cpu_relax() {
#if defined(__aarch64__) || defined(__arm__)
    asm volatile("yield" ::: "memory");
#elif defined(__x86_64__) || defined(_M_X64)
    asm volatile("pause" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

/**
 * Non-root hybrid spin-barrier worker pool with dynamic CPU affinity masking
 * tailored for the Snapdragon 870 (SM8250-AC) 1+3+4 Kryo 585 topology:
 *   - 0xF0: Prime (7) + Gold (4-6)  [default: avoids Silver stalls during decode]
 *   - 0x70: Gold only (4-6)         [sustained thermals]
 *   - 0xFF: All 8 cores (0-7)       [heavy prefill when cool]
 *   - 0x0F: Silver cluster (0-3)    [low power]
 *
 * Key optimizations over a classic mutex/condvar pool:
 *   - Calling thread executes chunk 0 itself (only N-1 background threads spawned).
 *   - Bounded spin-wait with ARM `yield` catches back-to-back layer barriers in <1 us
 *     with zero futex syscalls during active token decode.
 *   - Automatically parks workers on a condition variable when idle to preserve battery
 *     and thermals between chat turns (Dekker seq_cst protocol prevents lost wakeups).
 *   - Zero heap allocations or std::function indirection on dispatch.
 */
class AffinityPool {
public:
    using TaskFn = void (*)(void* ctx, int start, int end, int tid);

    static constexpr int kIdleSpinIters = 40000;     // ~100-250 us: stays hot across layers
    static constexpr int kBarrierSpinIters = 250000; // avoid sched_yield storm inside matmuls
    static constexpr const char* kPoolMode = "hybrid-spin-ws";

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
        mask_generation_.fetch_add(1, std::memory_order_seq_cst);
        apply_current_thread_affinity(normalized);
        std::lock_guard<std::mutex> lock(mutex_);
        cv_work_.notify_all();
    }

    uint64_t affinity_mask() const {
        return active_mask_.load(std::memory_order_acquire);
    }

    int worker_count() const {
        return total_threads_;
    }

    void resize(int num_workers) {
        const int clamped = (num_workers < 1) ? 1 : ((num_workers > 16) ? 16 : num_workers);
        if (total_threads_ == clamped && static_cast<int>(workers_.size()) == (clamped - 1)) {
            return;
        }
        stop();
        total_threads_ = clamped;
        stop_requested_.store(false, std::memory_order_release);
        sleeping_count_.store(0, std::memory_order_release);
        const int bg = clamped - 1;
        workers_.reserve(static_cast<size_t>(bg));
        for (int i = 0; i < bg; ++i) {
            workers_.emplace_back([this, tid = i + 1]() { worker_loop(tid); });
        }
    }

    template <typename Fn>
    void parallel_for(int count, const Fn& fn) {
        if (count <= 0) return;
        const int bg = static_cast<int>(workers_.size());
        if (bg == 0 || count < 2) {
            fn(0, count, 0);
            return;
        }
        auto thunk = [](void* ctx, int start, int end, int tid) {
            (*static_cast<const Fn*>(ctx))(start, end, tid);
        };
        dispatch_raw(count, thunk, const_cast<void*>(static_cast<const void*>(&fn)));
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
    static void run_work_range(TaskFn fn, void* ctx, int total, int tile,
                               int tid, std::atomic<int>& cursor) {
        if (!fn || total <= 0) return;
        while (true) {
            const int start = cursor.fetch_add(tile, std::memory_order_relaxed);
            if (start >= total) break;
            const int end = (start + tile > total) ? total : (start + tile);
            fn(ctx, start, end, tid);
        }
    }

    void dispatch_raw(int count, TaskFn fn, void* ctx) {
        const int n_threads = total_threads_;
        const int bg = static_cast<int>(workers_.size());

        // Pin calling thread lazily if affinity mask changed.
        static thread_local uint64_t caller_applied_gen = 0;
        const uint64_t cur_gen = mask_generation_.load(std::memory_order_acquire);
        if (caller_applied_gen != cur_gen) {
            apply_current_thread_affinity(active_mask_.load(std::memory_order_acquire));
            caller_applied_gen = cur_gen;
        }

        // Dynamic 4-row-aligned tiles for load-balancing Prime+Gold and mixed-quant rows.
        int tile = 0;
        if (count >= 128) {
            tile = (count / (n_threads * 16));
            tile = (tile + 3) & ~3; // align to 4-row SDOT kernel tile
            if (tile < 16) tile = 16;
            if (tile > 128) tile = 128;
        } else {
            tile = (count + n_threads - 1) / n_threads;
            if (tile < 1) tile = 1;
        }

        // Publish job before waking any parked workers.
        task_fn_.store(fn, std::memory_order_relaxed);
        task_ctx_.store(ctx, std::memory_order_relaxed);
        task_count_.store(count, std::memory_order_relaxed);
        task_tile_.store(tile, std::memory_order_relaxed);
        next_idx_.store(0, std::memory_order_relaxed);
        remaining_.store(bg, std::memory_order_relaxed);
        job_epoch_.fetch_add(1, std::memory_order_seq_cst);

        if (sleeping_count_.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lock(mutex_);
            cv_work_.notify_all();
        }

        // Calling thread executes tiles immediately instead of blocking.
        run_work_range(fn, ctx, count, tile, 0, next_idx_);

        // Spin-wait with ARM yield hint for peer workers to complete remaining tiles.
        int spins = 0;
        while (remaining_.load(std::memory_order_acquire) != 0) {
            if (spins < kBarrierSpinIters) {
                cpu_relax();
                ++spins;
            } else {
                std::this_thread::yield();
            }
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_requested_.store(true, std::memory_order_seq_cst);
        }
        cv_work_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) t.join();
        }
        workers_.clear();
        total_threads_ = 0;
    }

    void worker_loop(int tid) {
        uint64_t applied_gen = 0;
        uint64_t seen_epoch = job_epoch_.load(std::memory_order_acquire);
        while (true) {
            const uint64_t cur_gen = mask_generation_.load(std::memory_order_acquire);
            if (cur_gen != applied_gen) {
                apply_current_thread_affinity(active_mask_.load(std::memory_order_acquire));
                applied_gen = cur_gen;
            }

            // Phase 1: Bounded hybrid spin keeps workers warm across all layers of a token.
            int spins = 0;
            while (spins < kIdleSpinIters) {
                if (stop_requested_.load(std::memory_order_acquire)) return;
                if (job_epoch_.load(std::memory_order_acquire) != seen_epoch) break;
                if (mask_generation_.load(std::memory_order_acquire) != applied_gen) break;
                cpu_relax();
                ++spins;
            }

            // Phase 2: Park on condition variable when genuinely idle between chat turns.
            if (job_epoch_.load(std::memory_order_acquire) == seen_epoch &&
                !stop_requested_.load(std::memory_order_acquire) &&
                mask_generation_.load(std::memory_order_acquire) == applied_gen) {
                std::unique_lock<std::mutex> lock(mutex_);
                sleeping_count_.fetch_add(1, std::memory_order_seq_cst);
                cv_work_.wait(lock, [this, seen_epoch, applied_gen]() {
                    return stop_requested_.load(std::memory_order_acquire) ||
                           job_epoch_.load(std::memory_order_seq_cst) != seen_epoch ||
                           mask_generation_.load(std::memory_order_acquire) != applied_gen;
                });
                sleeping_count_.fetch_sub(1, std::memory_order_seq_cst);
            }

            if (stop_requested_.load(std::memory_order_acquire)) return;

            const uint64_t next_epoch = job_epoch_.load(std::memory_order_acquire);
            if (next_epoch == seen_epoch) continue;
            seen_epoch = next_epoch;

            const TaskFn fn = task_fn_.load(std::memory_order_relaxed);
            void* ctx = task_ctx_.load(std::memory_order_relaxed);
            const int total = task_count_.load(std::memory_order_relaxed);
            const int tile = task_tile_.load(std::memory_order_relaxed);
            run_work_range(fn, ctx, total, tile, tid, next_idx_);
            remaining_.fetch_sub(1, std::memory_order_release);
        }
    }

    alignas(64) std::atomic<uint64_t> job_epoch_{0};
    alignas(64) std::atomic<int> next_idx_{0};
    alignas(64) std::atomic<int> remaining_{0};
    alignas(64) std::atomic<int> sleeping_count_{0};

    std::atomic<uint64_t> active_mask_{0xF0ULL};
    std::atomic<uint64_t> mask_generation_{1};
    std::atomic<bool> stop_requested_{false};
    std::atomic<TaskFn> task_fn_{nullptr};
    std::atomic<void*> task_ctx_{nullptr};
    std::atomic<int> task_count_{0};
    std::atomic<int> task_tile_{32};

    std::mutex mutex_;
    std::condition_variable cv_work_;
    int total_threads_ = 0;
    std::vector<std::thread> workers_;
};

} // namespace munch
