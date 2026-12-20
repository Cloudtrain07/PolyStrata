#pragma once
// src/poly/wddm_runtime_floor.hpp - Windows WDDM runtime VRAM floor policy and periodic GPU queue kick helper.
//
// Pure C++ header with no platform or CUDA headers so CUDA/HIP/Metal/SYCL builds and standalone host unit tests
// (poly_vram_budget_test) share the exact same policy logic.

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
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

enum class KickTick {
    Continue,
    Done,
};

struct WddmPrefillKickPolicyInput {
    bool wddm_small_gpu = false;
    bool all_cached = false;
    int env_override_ms = -1;
};

constexpr int kDefaultWddmPrefillKickMs = 4;
constexpr int kMaxWddmPrefillKickMs = 1000;

// Parses STRATA_POLY_WDDM_PREFILL_KICK_MS:
//   - nullptr / empty / whitespace-only / "auto" -> -1 (auto policy)
//   - "0" / "off" / "false" / "no"               -> 0 (disabled)
//   - "on" / "true" / "yes"                      -> kDefaultWddmPrefillKickMs (4 ms)
//   - strict non-negative ASCII integer          -> clamped to [0, kMaxWddmPrefillKickMs]
//   - invalid value                              -> -1 (auto policy)
inline int parse_wddm_prefill_kick_env(const char* raw) noexcept {
    if (!raw) return -1;
    auto is_ascii_space = [](unsigned char c) noexcept {
        return c == ' ' || c == '\t' || c == '\r' || c == '\n' || c == '\v' || c == '\f';
    };
    auto ascii_lower = [](unsigned char c) noexcept -> char {
        return (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : static_cast<char>(c);
    };
    const char* b = raw;
    while (*b != '\0' && is_ascii_space(static_cast<unsigned char>(*b))) ++b;
    const char* e = b;
    while (*e != '\0') ++e;
    while (e > b && is_ascii_space(static_cast<unsigned char>(e[-1]))) --e;
    const size_t len = static_cast<size_t>(e - b);
    if (len == 0) return -1;
    auto ieq = [&](const char* lit) noexcept {
        size_t i = 0;
        for (; lit[i] != '\0'; ++i) {
            if (i >= len || ascii_lower(static_cast<unsigned char>(b[i])) != lit[i]) return false;
        }
        return i == len;
    };
    if (ieq("auto")) return -1;
    if (ieq("off") || ieq("false") || ieq("no")) return 0;
    if (ieq("on") || ieq("true") || ieq("yes")) return kDefaultWddmPrefillKickMs;
    uint64_t val = 0;
    for (const char* p = b; p < e; ++p) {
        const unsigned char c = static_cast<unsigned char>(*p);
        if (c < '0' || c > '9') return -1;
        if (val <= static_cast<uint64_t>(kMaxWddmPrefillKickMs)) {
            val = val * 10 + static_cast<uint64_t>(c - '0');
        }
    }
    if (val == 0) return 0;
    if (val > static_cast<uint64_t>(kMaxWddmPrefillKickMs)) return kMaxWddmPrefillKickMs;
    return static_cast<int>(val);
}

// Resolves the periodic WDDM prefill kick interval in milliseconds (0 disables cudaEventRecord/cudaEventQuery).
inline int resolve_wddm_prefill_kick_ms(const WddmPrefillKickPolicyInput& in) noexcept {
    if (in.env_override_ms == 0) return 0;
    if (in.env_override_ms > 0) return std::clamp(in.env_override_ms, 1, kMaxWddmPrefillKickMs);
    if (in.all_cached || !in.wddm_small_gpu) return 0;
    return kDefaultWddmPrefillKickMs;
}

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
