#pragma once
// src/poly/wddm_runtime_floor.hpp - Windows WDDM runtime VRAM floor policy and periodic GPU queue kick helper.
//
// Pure C++ header with no platform or CUDA headers so CUDA/HIP/Metal/SYCL builds and standalone host unit tests
// (poly_vram_budget_test) share the exact same policy logic.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <mutex>

namespace strata::poly {

struct WddmRuntimeMarginInput {
    bool wddm_small_gpu = false;     ///< <= 10 GiB Windows WDDM adapter
    uint64_t wddm_cliff_cap = 0;     ///< >0 when piecewise VMM mapping learned a multi-process cliff ceiling
    bool vram_physical = false;      ///< --vram-physical bypasses DXGI budget
    bool pool_claimed = false;       ///< --vram-pool claimed handles (pool owns its own reserve margin)
    bool ram_tight = false;          ///< host RAM tight relative to model size
    bool explicit_reserve = false;   ///< user passed --vram-reserve-mib >= 0
    bool batch_on = false;           ///< --batch > 0 concurrent multi-slot decode
    int reserve_mib = 0;             ///< load-time reserve_mib_
    int rec_room_mib = 0;            ///< temporary room during graph recording
};

struct WddmRuntimeMargins {
    int base_keep_mib = 0;
    int keep_mib = 0;
    int shrink_mib = 0;
};

// Computes runtime grow (`keep_mib`) and shrink (`shrink_mib`) margins in MiB for Engine::vram_budget_config().
//
// On <= 10 GiB Windows WDDM GPUs without a detected multi-process cliff (raw DXGI CurrentBudget active), secondary
// requests must not halve load-time reserve_mib_ down to 128-192 MiB (shrink floor 64-96 MiB): when local VidMm
// headroom drops that low during streamed-MoE KV growth, WDDM VidMm begins paging out CUDA module code and LUTs.
// Preserving reserve_mib_ as base_keep_mib and clamping the shrink floor to at least min(256/384 MiB, reserve_mib_ - 128)
// keeps a 128 MiB deadband against false post-graph shrinks while protecting secondary requests from VidMm paging.
// When wddm_cliff_cap > 0, snap.dxgi_budget_bytes is already clamped well below raw DXGI budget, so we keep a compact
// margin below the learned cliff without double-counting the startup reserve.
inline WddmRuntimeMargins compute_wddm_runtime_margins(const WddmRuntimeMarginInput& in) noexcept {
    const bool wddm_small_unclamped = in.wddm_small_gpu && !in.vram_physical && !in.pool_claimed &&
                                      in.wddm_cliff_cap == 0 && !in.explicit_reserve;
    const bool full_keep =
        in.explicit_reserve || in.ram_tight || wddm_small_unclamped || (in.wddm_small_gpu && in.batch_on);
    int base_keep_mib = full_keep ? std::max(in.reserve_mib, 0) : std::max(in.reserve_mib / 2, 128);
    if (in.wddm_cliff_cap > 0 && !in.explicit_reserve) {
        base_keep_mib = std::min(base_keep_mib, in.batch_on ? 192 : 128);
    }
    const int keep_mib = std::max(base_keep_mib + in.rec_room_mib, 0);
    int min_shrink_mib = 64;
    if (wddm_small_unclamped) {
        const int target_floor = in.batch_on ? 384 : 256;
        const int deadband_cap = in.reserve_mib > 0 ? std::max(in.reserve_mib - 128, 64) : target_floor;
        min_shrink_mib = std::min(target_floor, deadband_cap);
    } else if (in.wddm_small_gpu && !in.vram_physical && in.wddm_cliff_cap > 0 && !in.explicit_reserve) {
        min_shrink_mib = in.batch_on ? 128 : 96;
    }
    const int shrink_mib = std::max(keep_mib / 2, min_shrink_mib);
    return {base_keep_mib, keep_mib, shrink_mib};
}

struct WddmCliffStepInput {
    bool dxgi_ok = false;
    uint64_t peak_dxgi_budget = 0;
    uint64_t dxgi_budget = 0;
    uint64_t dxgi_usage = 0;
    uint64_t cuda_free = 0;
    uint64_t margin_bytes = 0;
    uint64_t cliff_drop_bytes = uint64_t(256) << 20;
};

struct WddmCliffStepDecision {
    bool budget_collapsed = false;
    bool over_margin = false;
    uint64_t next_peak_dxgi_budget = 0;
};

// Evaluates one mapped piece under Windows WDDM. A DXGI budget drop of at least cliff_drop_bytes only triggers
// cliff rollback when margin is also breached (either cuda_free < margin_bytes or DXGI usage+margin > budget).
// A non-fatal external budget dip with healthy margin remaining re-baselines peak_dxgi_budget to the new budget.
inline WddmCliffStepDecision evaluate_wddm_cliff_step(const WddmCliffStepInput& in) noexcept {
    WddmCliffStepDecision out{};
    const bool over_cuda = in.cuda_free < in.margin_bytes;
    const bool over_dxgi =
        in.dxgi_ok && (in.dxgi_usage > in.dxgi_budget || (in.dxgi_budget - in.dxgi_usage) < in.margin_bytes);
    out.over_margin = over_cuda || over_dxgi;
    const bool budget_dropped =
        in.dxgi_ok && in.peak_dxgi_budget >= in.cliff_drop_bytes &&
        in.dxgi_budget <= (in.peak_dxgi_budget - in.cliff_drop_bytes);
    if (budget_dropped && out.over_margin) {
        out.budget_collapsed = true;
        out.next_peak_dxgi_budget = in.peak_dxgi_budget;
    } else if (budget_dropped && !out.over_margin) {
        out.next_peak_dxgi_budget = in.dxgi_budget;
    } else if (in.dxgi_ok && in.dxgi_budget > in.peak_dxgi_budget) {
        out.next_peak_dxgi_budget = in.dxgi_budget;
    } else {
        out.next_peak_dxgi_budget = in.peak_dxgi_budget;
    }
    return out;
}

struct WddmCliffRollbackInput {
    bool dxgi_ok = false;
    bool budget_collapsed = false;
    bool cliff_recovered = false;
    uint64_t peak_dxgi_budget = 0;
    uint64_t dxgi_budget = 0;
    uint64_t dxgi_usage = 0;
    uint64_t cuda_free = 0;
    uint64_t margin_bytes = 0;
    uint64_t target_cap_margin = 0;
    uint64_t current_cliff_cap = 0;
    uint64_t cliff_drop_bytes = uint64_t(256) << 20;
};

struct WddmCliffRollbackDecision {
    bool cliff_recovered = false;
    bool learned_cliff_cap = false;
    uint64_t next_cliff_cap = 0;
    bool should_stop = false;
};

// Evaluates one unmap step while backing off from a WDDM VRAM cliff or margin breach.
// Uses overflow-safe subtraction (limit >= usage && (limit - usage) >= margin).
inline WddmCliffRollbackDecision evaluate_wddm_cliff_rollback(const WddmCliffRollbackInput& in) noexcept {
    const auto fits = [](uint64_t limit, uint64_t usage, uint64_t margin) noexcept {
        return limit >= usage && (limit - usage) >= margin;
    };
    WddmCliffRollbackDecision out{};
    out.cliff_recovered = in.cliff_recovered;
    out.next_cliff_cap = in.current_cliff_cap;
    const bool budget_rebounded =
        in.budget_collapsed &&
        ((in.peak_dxgi_budget <= in.cliff_drop_bytes) || (in.dxgi_budget > in.peak_dxgi_budget - in.cliff_drop_bytes));
    if (in.budget_collapsed && !out.cliff_recovered && in.dxgi_ok && budget_rebounded &&
        in.cuda_free >= in.target_cap_margin && fits(in.dxgi_budget, in.dxgi_usage, in.target_cap_margin)) {
        out.cliff_recovered = true;
        out.learned_cliff_cap = true;
        out.next_cliff_cap =
            (in.current_cliff_cap == 0) ? in.dxgi_usage : std::min<uint64_t>(in.current_cliff_cap, in.dxgi_usage);
    }
    const bool ok_raw = !in.dxgi_ok || fits(in.dxgi_budget, in.dxgi_usage, in.margin_bytes);
    const bool ok_cap = !in.dxgi_ok || out.next_cliff_cap == 0 ||
                        fits(out.next_cliff_cap, in.dxgi_usage, in.target_cap_margin);
    if (in.budget_collapsed && out.cliff_recovered) {
        out.should_stop = in.cuda_free >= in.target_cap_margin && ok_raw && ok_cap;
    } else {
        out.should_stop = in.cuda_free >= in.margin_bytes && ok_raw && ok_cap;
    }
    return out;
}

// Updates the active WDDM cliff cap and pairs cliff_peak_budget with it: only records peak_budget when
// establishing the first cap or tightening to a lower cap (prev_cap == 0 || new_cap < prev_cap) so a
// tighter cap learned during a transient external-app dip clears once raw DXGI budget rebounds.
inline void record_wddm_cliff_cap(uint64_t& cliff_cap, uint64_t& cliff_peak_budget, uint64_t candidate_cap,
                                  uint64_t peak_budget) noexcept {
    const uint64_t prev_cap = cliff_cap;
    const uint64_t new_cap = (prev_cap == 0) ? candidate_cap : std::min<uint64_t>(prev_cap, candidate_cap);
    cliff_cap = new_cap;
    if (prev_cap == 0 || new_cap < prev_cap) {
        cliff_peak_budget = peak_budget;
    }
}

// Clears a learned wddm_cliff_cap once raw DXGI budget expands at least recover_jump_bytes above the
// pre-collapse peak budget (e.g. after a transient external app such as UE5 exits).
inline bool should_clear_wddm_cliff_cap(bool dxgi_ok, uint64_t raw_dxgi_budget, uint64_t cliff_cap,
                                        uint64_t cliff_peak_budget,
                                        uint64_t recover_jump_bytes = uint64_t(256) << 20) noexcept {
    return dxgi_ok && cliff_cap > 0 && cliff_peak_budget > 0 && raw_dxgi_budget > cliff_peak_budget &&
           (raw_dxgi_budget - cliff_peak_budget) >= recover_jump_bytes;
}

enum class KickTick {
    Continue,
    Done,
};

// Waits until `done` becomes true. Zero overhead on the fast path where `done` is already true.
// While waiting on the slow path with `poll_interval > 0`, wakes periodically, drops `mtx`, and invokes `on_tick()`
// so Windows WDDM callers can call `cudaEventQuery` outside the lock to kick deferred WDDM command-buffer submission
// and surface async GPU faults immediately instead of hanging until watchdog timeout.
template <class TickFn>
inline void wait_with_periodic_kick(std::mutex& mtx, std::condition_variable& cv, const std::atomic<bool>& done,
                                    std::chrono::milliseconds poll_interval, TickFn&& on_tick) {
    if (done.load(std::memory_order_acquire)) return;
    std::unique_lock<std::mutex> lk(mtx);
    bool polling = poll_interval.count() > 0;
    while (!done.load(std::memory_order_acquire)) {
        if (!polling) {
            cv.wait(lk, [&] { return done.load(std::memory_order_acquire); });
            break;
        }
        if (cv.wait_for(lk, poll_interval, [&] { return done.load(std::memory_order_acquire); })) {
            break;
        }
        lk.unlock();
        const KickTick res = on_tick();
        if (res == KickTick::Done) polling = false;
        lk.lock();
    }
}

}  // namespace strata::poly
