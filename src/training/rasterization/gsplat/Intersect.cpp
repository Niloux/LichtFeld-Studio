/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Intersect.h"
#include "Common.h"
#include "GutProfile.h"
#include "IntersectionCount.h"
#include "Ops.h"
#include "core/cuda/vmm_device_buffer.hpp"
#include "core/environment.hpp"
#include "core/error.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <format>
#include <limits>
#include <optional>
#include <string_view>
#include <utility>

namespace gsplat_lfs {

    namespace {
        bool use_packed_keys32() {
            static const bool enabled = [] {
                const char* v = std::getenv("LFS_GUT_KEYS32");
                return v == nullptr || v[0] != '0';
            }();
            return enabled;
        }

        bool use_lpt_tile_order() {
            static const bool enabled = [] {
                const char* v = std::getenv("LFS_GUT_LPT");
                return v == nullptr || v[0] != '0';
            }();
            return enabled;
        }

        struct IntersectBufferCache {
            struct RollingPeak {
                static constexpr size_t kBucketCalls = 256;
                static constexpr size_t kBucketCount = 2;

                std::array<size_t, kBucketCount> maxima{};
                std::array<size_t, kBucketCount> counts{};
                size_t active_bucket = 0;
                size_t samples = 0;

                void observe(const size_t value) {
                    if (counts[active_bucket] == kBucketCalls) {
                        active_bucket = (active_bucket + 1) % kBucketCount;
                        counts[active_bucket] = 0;
                        maxima[active_bucket] = 0;
                    }
                    maxima[active_bucket] = std::max(maxima[active_bucket], value);
                    ++counts[active_bucket];
                    ++samples;
                }

                [[nodiscard]] size_t peak() const noexcept {
                    return std::max(maxima[0], maxima[1]);
                }

                [[nodiscard]] bool has_samples() const noexcept {
                    return samples != 0;
                }
            };

            static constexpr size_t kTrimWindowCalls = 512;
            static constexpr size_t kTrimHysteresisBytes = 64u * 1024u * 1024u;

            lfs::core::VmmDeviceBuffer cum_tiles;
            // Separate regions keep both addresses stable as the count grows.
            std::optional<lfs::core::VmmDeviceBuffer> isect_ids_storage;
            std::optional<lfs::core::VmmDeviceBuffer> isect_values_storage;
            std::optional<lfs::core::VmmDeviceBuffer> sort_ids_storage;
            std::optional<lfs::core::VmmDeviceBuffer> sort_values_storage;
            // Depth sort of the elements: keys, keys_alt, values, values_alt.
            std::optional<lfs::core::VmmDeviceBuffer> depth_order_storage;
            // Persistent LPT scheduling buffer (4 * n_tiles u32/i32).
            std::optional<lfs::core::VmmDeviceBuffer> tile_order_storage;
            size_t cum_tiles_capacity = 0;
            size_t isect_capacity = 0;
            size_t isect_ids_bytes_cap = 0;
            size_t isect_vals_cap = 0;
            size_t sort_capacity = 0;
            size_t sort_ids_bytes_cap = 0;
            size_t sort_vals_cap = 0;
            size_t tile_order_capacity = 0;
            size_t last_key_bytes = sizeof(int64_t);
            size_t pair_budget = 0;
            size_t raw_pair_budget = 0;
            cudaEvent_t sort_reuse_event = nullptr;
            bool sort_reuse_event_recorded = false;
            int64_t* h_n_isects_pinned = nullptr;
            bool h_n_isects_is_pinned = false;
            static constexpr size_t kPinnedRowCountCap = 1024;
            uint64_t* h_row_counts_pinned = nullptr;
            bool h_row_counts_is_pinned = false;
            cudaEvent_t n_isects_ready_event = nullptr;
            size_t cub_sort_ws_bytes = 0;
            int64_t cub_sort_n = 0;
            uint32_t cub_sort_end_bit = 0;
            RollingPeak cum_tiles_peak;
            RollingPeak isect_peak;
            double mean_intersection_count = 0.0;
            double dev_intersection_count = 0.0;
            double spec_headroom = 1.0;
            size_t call_count = 0;
            bool trim_used_in_window = false;
            cudaStream_t bound_stream = nullptr;
            bool has_bound_stream = false;

            IntersectBufferCache() {
#if CUDART_VERSION >= 11020
                void* ptr = nullptr;
                if (cudaMallocHost(&ptr, sizeof(int64_t)) == cudaSuccess) {
                    h_n_isects_pinned = static_cast<int64_t*>(ptr);
                    h_n_isects_is_pinned = true;
                    *h_n_isects_pinned = 0;
                }
#endif
                if (!h_n_isects_pinned) {
                    h_n_isects_pinned = new int64_t(0);
                    h_n_isects_is_pinned = false;
                }
#if CUDART_VERSION >= 11020
                {
                    void* rptr = nullptr;
                    if (cudaMallocHost(&rptr, kPinnedRowCountCap * sizeof(uint64_t)) == cudaSuccess) {
                        h_row_counts_pinned = static_cast<uint64_t*>(rptr);
                        h_row_counts_is_pinned = true;
                    }
                }
#endif
                if (!h_row_counts_pinned) {
                    h_row_counts_pinned = new uint64_t[kPinnedRowCountCap]{};
                    h_row_counts_is_pinned = false;
                }
                if (cudaEventCreateWithFlags(&n_isects_ready_event, cudaEventDisableTiming) !=
                    cudaSuccess) {
                    n_isects_ready_event = nullptr;
                }
            }

            [[nodiscard]] size_t granularity_bytes() const noexcept {
                if (cum_tiles) {
                    return cum_tiles.granularity_bytes();
                }
                if (isect_ids_storage) {
                    return isect_ids_storage->granularity_bytes();
                }
                if (isect_values_storage) {
                    return isect_values_storage->granularity_bytes();
                }
                if (sort_ids_storage) {
                    return sort_ids_storage->granularity_bytes();
                }
                if (sort_values_storage) {
                    return sort_values_storage->granularity_bytes();
                }
                return lfs::core::VmmDeviceBuffer::kGranularityBytes;
            }

            [[nodiscard]] size_t pair_committed_bytes() const noexcept {
                size_t bytes = 0;
                for (const auto* storage : {&isect_ids_storage, &isect_values_storage,
                                            &sort_ids_storage, &sort_values_storage}) {
                    if (*storage) {
                        bytes += (*storage)->committed_bytes();
                    }
                }
                return bytes;
            }

            size_t pair_reservation_bytes(const size_t element_bytes) const {
                constexpr size_t kMaxIntersectionCount =
                    static_cast<size_t>(std::numeric_limits<int32_t>::max());
                constexpr size_t kPairBytes =
                    kMaxIntersectionCount * (sizeof(int64_t) + sizeof(int32_t));

                size_t free_bytes = 0;
                size_t total_bytes = 0;
                LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes),
                                   "gsplat VMM intersection reservation sizing");
                (void)free_bytes;
                const size_t granularity = granularity_bytes();
                const size_t pair_budget = std::max(
                    granularity, (std::min(total_bytes, kPairBytes) / granularity) * granularity);
                const size_t element_budget = pair_budget / (sizeof(int64_t) + sizeof(int32_t));
                return std::max(
                    granularity,
                    ((element_budget * element_bytes + granularity - 1) / granularity) *
                        granularity);
            }

            static lfs::core::VmmDeviceBuffer create_vmm_buffer(
                const size_t reservation_bytes, const char* label) {
                auto result = lfs::core::VmmDeviceBuffer::create(reservation_bytes, label);
                if (!result) {
                    throw lfs::Exception(std::move(result).error());
                }
                return std::move(*result);
            }

            static void commit_vmm_buffer(lfs::core::VmmDeviceBuffer& buffer,
                                          const size_t bytes) {
                auto result = buffer.commit(bytes);
                if (!result) {
                    throw lfs::Exception(std::move(result).error());
                }
            }

            static void decommit_vmm_buffer(lfs::core::VmmDeviceBuffer& buffer,
                                            const size_t bytes) {
                auto result = buffer.decommit_tail(bytes);
                if (!result) {
                    throw lfs::Exception(std::move(result).error());
                }
            }

            static bool exceeds_hysteresis(const lfs::core::VmmDeviceBuffer& buffer,
                                           const size_t required_bytes) {
                return buffer && buffer.committed_bytes() > required_bytes &&
                       buffer.committed_bytes() - required_bytes >= kTrimHysteresisBytes;
            }

            void update_capacities() {
                cum_tiles_capacity = cum_tiles
                                         ? cum_tiles.committed_bytes() / sizeof(int64_t)
                                         : 0;
                isect_ids_bytes_cap = isect_ids_storage ? isect_ids_storage->committed_bytes() : 0;
                isect_vals_cap = isect_values_storage
                                     ? isect_values_storage->committed_bytes() / sizeof(int32_t)
                                     : 0;
                isect_capacity = std::min(isect_ids_bytes_cap / sizeof(int64_t), isect_vals_cap);
                sort_ids_bytes_cap = sort_ids_storage ? sort_ids_storage->committed_bytes() : 0;
                sort_vals_cap = sort_values_storage
                                    ? sort_values_storage->committed_bytes() / sizeof(int32_t)
                                    : 0;
                sort_capacity = std::min(sort_ids_bytes_cap / sizeof(int64_t), sort_vals_cap);
            }

            void trim_to_recent_peak() {
                if (trim_used_in_window || !has_bound_stream) {
                    return;
                }

                const size_t cum_need = cum_tiles_peak.has_samples()
                                            ? checked_bytes(cum_tiles_peak.peak(), sizeof(int64_t),
                                                            "gsplat cumulative tile trim")
                                            : 0;
                const size_t isect_need = isect_peak.has_samples()
                                              ? checked_bytes(isect_peak.peak(), last_key_bytes,
                                                              "gsplat intersection trim")
                                              : 0;
                const size_t value_need = isect_peak.has_samples()
                                              ? checked_bytes(isect_peak.peak(), sizeof(int32_t),
                                                              "gsplat flatten-id trim")
                                              : 0;
                const size_t depth_order_need = cum_tiles_peak.has_samples()
                                                    ? checked_bytes(cum_tiles_peak.peak(), 4 * sizeof(uint32_t),
                                                                    "gsplat depth order trim")
                                                    : 0;
                const bool should_trim =
                    exceeds_hysteresis(cum_tiles, cum_need) ||
                    (isect_ids_storage && exceeds_hysteresis(*isect_ids_storage, isect_need)) ||
                    (isect_values_storage &&
                     exceeds_hysteresis(*isect_values_storage, value_need)) ||
                    (sort_ids_storage && exceeds_hysteresis(*sort_ids_storage, isect_need)) ||
                    (sort_values_storage &&
                     exceeds_hysteresis(*sort_values_storage, value_need)) ||
                    (depth_order_storage &&
                     exceeds_hysteresis(*depth_order_storage, depth_order_need));
                if (!should_trim) {
                    return;
                }

                if (sort_reuse_event && sort_reuse_event_recorded) {
                    LFS_CUDA_CHECK_MSG(
                        cudaEventSynchronize(sort_reuse_event),
                        "gsplat sort-cache trim event wait");
                }
                if (n_isects_ready_event) {
                    LFS_CUDA_CHECK_MSG(
                        cudaEventSynchronize(n_isects_ready_event),
                        "gsplat intersection-count trim event wait");
                }
                LFS_CUDA_CHECK_MSG(
                    cudaStreamSynchronize(bound_stream),
                    "gsplat intersection-cache trim stream wait");

                if (cum_tiles) {
                    decommit_vmm_buffer(cum_tiles, cum_need);
                }
                if (isect_ids_storage) {
                    decommit_vmm_buffer(*isect_ids_storage, isect_need);
                }
                if (isect_values_storage) {
                    decommit_vmm_buffer(*isect_values_storage, value_need);
                }
                if (sort_ids_storage) {
                    decommit_vmm_buffer(*sort_ids_storage, isect_need);
                }
                if (sort_values_storage) {
                    decommit_vmm_buffer(*sort_values_storage, value_need);
                }
                if (depth_order_storage) {
                    decommit_vmm_buffer(*depth_order_storage, depth_order_need);
                }
                update_capacities();
                cub_sort_ws_bytes = 0;
                cub_sort_n = 0;
                trim_used_in_window = true;
            }

            void begin_call(const size_t n_elements, cudaStream_t stream) {
                ++call_count;
                if (call_count > 1 && (call_count - 1) % kTrimWindowCalls == 0) {
                    trim_used_in_window = false;
                }
                cum_tiles_peak.observe(n_elements);
                if (has_bound_stream && bound_stream != stream) {
                    LFS_CUDA_CHECK_MSG(
                        cudaStreamSynchronize(bound_stream),
                        "gsplat intersection-cache stream handoff");
                }
                trim_to_recent_peak();
                bound_stream = stream;
                has_bound_stream = true;
            }

            void finish_call(const int64_t n_isects) {
                if (n_isects >= 0) {
                    isect_peak.observe(static_cast<size_t>(n_isects));
                    const double count = static_cast<double>(n_isects);
                    if (isect_peak.samples == 1) {
                        mean_intersection_count = count;
                        dev_intersection_count = 0.0;
                    } else {
                        const double err = std::abs(count - mean_intersection_count);
                        mean_intersection_count = 0.9 * mean_intersection_count + 0.1 * count;
                        dev_intersection_count = 0.9 * dev_intersection_count + 0.1 * err;
                    }
                }
            }

            int64_t* isect_ids() const {
                return isect_ids_storage ? isect_ids_storage->as<int64_t>() : nullptr;
            }

            uint32_t* isect_keys32() const {
                return isect_ids_storage ? isect_ids_storage->as<uint32_t>() : nullptr;
            }

            int32_t* flatten_ids() const {
                return isect_values_storage ? isect_values_storage->as<int32_t>() : nullptr;
            }

            int64_t* sorted_isect_ids() const {
                return sort_ids_storage ? sort_ids_storage->as<int64_t>() : nullptr;
            }

            uint32_t* sorted_isect_keys32() const {
                return sort_ids_storage ? sort_ids_storage->as<uint32_t>() : nullptr;
            }

            int32_t* sorted_flatten_ids() const {
                return sort_values_storage ? sort_values_storage->as<int32_t>() : nullptr;
            }

            uint32_t* tile_order_buffers(const size_t n_tiles) {
                const size_t bytes = checked_bytes(n_tiles, 4 * sizeof(uint32_t), "gsplat LPT tile order");
                if (!tile_order_storage) {
                    tile_order_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int32_t)), "rasterizer.gsplat.lpt_tile_order");
                }
                if (tile_order_storage->committed_bytes() < bytes) {
                    commit_vmm_buffer(*tile_order_storage, bytes);
                    tile_order_capacity = tile_order_storage->committed_bytes() / (4 * sizeof(uint32_t));
                }
                return tile_order_storage->as<uint32_t>();
            }

            void ensure_cum_tiles(size_t n_elements) {
                if (n_elements <= cum_tiles_capacity && cum_tiles) {
                    return;
                }
                if (n_elements > cum_tiles_capacity) {
                    if (!cum_tiles) {
                        cum_tiles = create_vmm_buffer(
                            pair_reservation_bytes(sizeof(int64_t)),
                            "rasterizer.gsplat.cumulative_tiles");
                    }
                    commit_vmm_buffer(
                        cum_tiles,
                        checked_bytes(n_elements, sizeof(int64_t),
                                      "gsplat cumulative tiles"));
                    cum_tiles_capacity = cum_tiles.committed_bytes() / sizeof(int64_t);
                }
            }

            uint32_t* depth_order_buffers(const size_t n_elements) {
                const size_t bytes = checked_bytes(n_elements, 4 * sizeof(uint32_t), "gsplat depth order");
                if (!depth_order_storage) {
                    depth_order_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int32_t)), "rasterizer.gsplat.depth_order");
                }
                if (depth_order_storage->committed_bytes() < bytes) {
                    commit_vmm_buffer(*depth_order_storage, bytes);
                }
                return depth_order_storage->as<uint32_t>();
            }

            void ensure_isect_buffers(size_t n_isects, size_t key_bytes = sizeof(int64_t)) {
                if (n_isects == 0) {
                    return;
                }
                const size_t need_key_bytes =
                    checked_bytes(n_isects, key_bytes, "gsplat intersection ids");
                const size_t need_val_bytes =
                    checked_bytes(n_isects, sizeof(int32_t), "gsplat intersection flatten ids");
                if (need_key_bytes <= isect_ids_bytes_cap && n_isects <= isect_vals_cap) {
                    return;
                }
                if (!isect_ids_storage) {
                    isect_ids_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int64_t)),
                        "rasterizer.gsplat.intersection_ids");
                }
                if (!isect_values_storage) {
                    isect_values_storage = create_vmm_buffer(
                        pair_reservation_bytes(sizeof(int32_t)),
                        "rasterizer.gsplat.intersection_flatten_ids");
                }
                commit_vmm_buffer(*isect_ids_storage, need_key_bytes);
                commit_vmm_buffer(*isect_values_storage, need_val_bytes);
                isect_ids_bytes_cap = isect_ids_storage->committed_bytes();
                isect_vals_cap = isect_values_storage->committed_bytes() / sizeof(int32_t);
                isect_capacity = std::min(isect_ids_bytes_cap / sizeof(int64_t), isect_vals_cap);
                cub_sort_ws_bytes = 0;
                cub_sort_n = 0;
            }

            void ensure_sort_buffers(size_t n_isects, cudaStream_t stream,
                                     size_t key_bytes = sizeof(int64_t)) {
                if (!sort_reuse_event) {
                    LFS_CUDA_CHECK_MSG(
                        cudaEventCreateWithFlags(&sort_reuse_event, cudaEventDisableTiming),
                        "gsplat sort-cache event creation");
                }
                if (sort_reuse_event_recorded) {
                    LFS_CUDA_CHECK_MSG(
                        cudaStreamWaitEvent(stream, sort_reuse_event, 0),
                        "gsplat sort-cache stream handoff");
                }
                const size_t need_key_bytes =
                    checked_bytes(n_isects, key_bytes, "gsplat sorted intersection ids");
                const size_t need_val_bytes =
                    checked_bytes(n_isects, sizeof(int32_t), "gsplat sorted intersection flatten ids");
                if (need_key_bytes > sort_ids_bytes_cap || n_isects > sort_vals_cap) {
                    if (!sort_ids_storage) {
                        sort_ids_storage = create_vmm_buffer(
                            pair_reservation_bytes(sizeof(int64_t)),
                            "rasterizer.gsplat.sorted_intersection_ids");
                    }
                    if (!sort_values_storage) {
                        sort_values_storage = create_vmm_buffer(
                            pair_reservation_bytes(sizeof(int32_t)),
                            "rasterizer.gsplat.sorted_intersection_flatten_ids");
                    }
                    commit_vmm_buffer(*sort_ids_storage, need_key_bytes);
                    commit_vmm_buffer(*sort_values_storage, need_val_bytes);
                    sort_ids_bytes_cap = sort_ids_storage->committed_bytes();
                    sort_vals_cap = sort_values_storage->committed_bytes() / sizeof(int32_t);
                    sort_capacity = std::min(sort_ids_bytes_cap / sizeof(int64_t), sort_vals_cap);
                    cub_sort_ws_bytes = 0;
                    cub_sort_n = 0;
                }
            }

            void record_sort_use(cudaStream_t stream) {
                LFS_ASSERT(sort_reuse_event != nullptr);
                const cudaError_t status = cudaEventRecord(sort_reuse_event, stream);
                if (status != cudaSuccess) {
                    // Without an event, the only safe recovery is to drain the
                    // stream before allowing another caller to reuse the cache.
                    sort_reuse_event_recorded = false;
                    const cudaError_t sync_status = cudaStreamSynchronize(stream);
                    if (sync_status != cudaSuccess) {
                        lfs::core::ensure_cuda_success(
                            sync_status, "cudaStreamSynchronize(gsplat sort-cache fallback)", {},
                            LFS_SOURCE_SITE_CURRENT(),
                            lfs::core::CudaFailureDisposition::LogOnly);
                    }
                    LFS_ENSURE_CUDA_SUCCESS_MSG(
                        status, "cudaEventRecord(gsplat sort cache)",
                        "fallback=stream synchronization");
                }
                sort_reuse_event_recorded = true;
            }

            bool release() noexcept {
                cum_tiles.release();
                isect_ids_storage.reset();
                isect_values_storage.reset();
                sort_ids_storage.reset();
                sort_values_storage.reset();
                depth_order_storage.reset();
                tile_order_storage.reset();
                cum_tiles_capacity = 0;
                isect_capacity = 0;
                isect_ids_bytes_cap = 0;
                isect_vals_cap = 0;
                sort_capacity = 0;
                sort_ids_bytes_cap = 0;
                sort_vals_cap = 0;
                tile_order_capacity = 0;
                last_key_bytes = sizeof(int64_t);
                pair_budget = 0;
                cum_tiles_peak = {};
                isect_peak = {};
                mean_intersection_count = 0.0;
                call_count = 0;
                trim_used_in_window = false;
                bound_stream = nullptr;
                has_bound_stream = false;
                cub_sort_ws_bytes = 0;
                cub_sort_n = 0;
                cub_sort_end_bit = 0;
                cudaEvent_t event = std::exchange(sort_reuse_event, nullptr);
                sort_reuse_event_recorded = false;
                if (event) {
                    const cudaError_t status = cudaEventDestroy(event);
                    if (status != cudaSuccess) {
                        lfs::core::ensure_cuda_success(
                            status, "cudaEventDestroy(gsplat sort cache)", {},
                            LFS_SOURCE_SITE_CURRENT(),
                            lfs::core::CudaFailureDisposition::LogOnlyNoLatch);
                    }
                }
                // Pinned n_isects slot + event stay for the TLS lifetime so a
                // mid-process release does not break a later forward on this thread.
                const bool cub_released = release_gsplat_cub_workspace();
                const bool color_grad_released = release_gsplat_color_grad_workspace();
                return !cum_tiles && !isect_ids_storage && !isect_values_storage &&
                       !sort_ids_storage && !sort_values_storage && !depth_order_storage &&
                       !tile_order_storage &&
                       sort_reuse_event == nullptr && cub_released &&
                       color_grad_released;
            }

            ~IntersectBufferCache() {
                release();
                cudaEvent_t count_event = std::exchange(n_isects_ready_event, nullptr);
                if (count_event) {
                    (void)cudaEventDestroy(count_event);
                }
                if (h_n_isects_pinned) {
                    if (h_n_isects_is_pinned) {
                        (void)cudaFreeHost(h_n_isects_pinned);
                    } else {
                        delete h_n_isects_pinned;
                    }
                    h_n_isects_pinned = nullptr;
                }
                if (h_row_counts_pinned) {
                    if (h_row_counts_is_pinned) {
                        (void)cudaFreeHost(h_row_counts_pinned);
                    } else {
                        delete[] h_row_counts_pinned;
                    }
                    h_row_counts_pinned = nullptr;
                }
            }
        };

        IntersectBufferCache& get_cache() {
            static thread_local IntersectBufferCache cache;
            return cache;
        }
    } // namespace

    bool release_intersect_thread_local_cache() noexcept {
        return get_cache().release();
    }

    IntersectCacheStats intersect_thread_local_cache_stats() noexcept {
        const auto& cache = get_cache();
        IntersectCacheStats stats{};
        auto buf_bytes = [](const auto& opt_buf) -> size_t {
            return opt_buf ? opt_buf->committed_bytes() : 0;
        };
        stats.cum_tiles_bytes = cache.cum_tiles ? cache.cum_tiles.committed_bytes() : 0;
        stats.isect_ids_bytes = buf_bytes(cache.isect_ids_storage);
        stats.isect_values_bytes = buf_bytes(cache.isect_values_storage);
        stats.sort_ids_bytes = buf_bytes(cache.sort_ids_storage);
        stats.sort_values_bytes = buf_bytes(cache.sort_values_storage);
        stats.depth_order_bytes = buf_bytes(cache.depth_order_storage);
        stats.tile_order_bytes = buf_bytes(cache.tile_order_storage);
        stats.total_committed_bytes =
            stats.cum_tiles_bytes + stats.isect_ids_bytes + stats.isect_values_bytes +
            stats.sort_ids_bytes + stats.sort_values_bytes + stats.depth_order_bytes +
            stats.tile_order_bytes;
        return stats;
    }

    IntersectTileResult intersect_tile(
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const int32_t* camera_ids,
        const int32_t* gaussian_ids,
        uint32_t C,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sort,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream,
        int32_t* isect_offsets, TileRange tiles, const float* conics,
        const uint32_t* tile_sub_masks, const IntersectQueuedFn& before_count_wait,
        const IntersectArenaHooks* arena_hooks) {
        auto bounds_failure = [](const std::string& message, lfs::ErrorCode code = lfs::ErrorCode::BoundsViolation) {
            throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                .code = code,
                .domain = lfs::ErrorDomain::Rendering,
                .user_message = message,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        };
        const bool packed = (camera_ids != nullptr && gaussian_ids != nullptr);
        const uint64_t dense_elements = static_cast<uint64_t>(C) * N;
        const uint64_t tile_count = static_cast<uint64_t>(tile_width) * tile_height;
        if (C == 0 || tile_count == 0 || tile_count > INT32_MAX ||
            (!packed && dense_elements > INT32_MAX)) {
            bounds_failure("gsplat primitive or tile grid exceeds the supported index range");
        }
        if ((tiles.end == UINT32_MAX && tiles.begin != 0) ||
            (tiles.end != UINT32_MAX && (tiles.begin >= tiles.end || tiles.end > tile_count))) {
            bounds_failure("gsplat tile batch is outside the image grid");
        }
        uint32_t n_elements = packed ? 0 : static_cast<uint32_t>(dense_elements);
        uint32_t nnz = 0;

        uint32_t n_tiles = static_cast<uint32_t>(tile_count);
        uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1;
        uint32_t cam_n_bits = static_cast<uint32_t>(floor(log2(C))) + 1;
        if (tile_n_bits + cam_n_bits > 32) {
            bounds_failure("gsplat camera/tile key exceeds 64 bits");
        }

        IntersectTileResult result = {};
        result.tiles_per_gauss = tiles_per_gauss_out;
        result.isect_ids = nullptr;
        result.flatten_ids = nullptr;
        result.n_isects = 0;
        result.n_sort = 0;

        if (n_elements == 0 && nnz == 0) {
            return result;
        }

        auto& cache = get_cache();

        if (arena_hooks != nullptr) {
            LFS_ASSERT_MSG(arena_hooks->allocate && arena_hooks->mark && arena_hooks->rewind,
                           "gsplat arena hooks missing required callbacks");
            // Update pair budget cleanly without triggering TLS VMM cache allocations.
            const size_t calls_seen = cache.call_count;
            if (cache.raw_pair_budget == 0 || (calls_seen & 31u) == 0) {
                size_t free_bytes = 0, total_bytes = 0;
                LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes), "gsplat pair budget");
                cache.raw_pair_budget = std::max<size_t>(
                    1, std::min<size_t>(INT32_MAX, free_bytes / 32));
            }
            ++cache.call_count;
            cache.pair_budget = cache.raw_pair_budget;
            if (const auto value = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET")) {
                const auto requested = lfs::core::environment::unsigned_integer<size_t>(*value);
                if (requested && *requested > 0) {
                    cache.pair_budget = std::min(cache.pair_budget, *requested);
                }
            }
            const bool single_tile = n_tiles == 1 || (tiles.end != UINT32_MAX && tiles.end - tiles.begin == 1);
            const size_t budget = std::min<size_t>(INT32_MAX, single_tile
                                                                  ? std::max<size_t>(n_elements, cache.pair_budget)
                                                                  : cache.pair_budget);

            const uint32_t subs =
                (tile_size % kCullSubTile == 0) ? (tile_size / kCullSubTile) : 0u;
            const uint32_t mask_bits = subs * subs;
            const bool want_sub_masks = (sort && !packed) && conics != nullptr &&
                                        tile_keys_fit_sub_masks(tile_size);
            const bool use_keys32 = want_sub_masks && use_packed_keys32() && mask_bits > 0u &&
                                    (mask_bits + tile_n_bits + cam_n_bits <= 32u);
            const size_t key_bytes = use_keys32 ? sizeof(uint32_t) : sizeof(int64_t);
            result.sub_tile_masks = want_sub_masks;

            auto align256 = [](const size_t bytes) -> size_t {
                return (bytes + 255u) & ~size_t{255};
            };

            // Pass 0: count intersections per tile row (and total per splat into tiles_per_gauss_out).
            const size_t mark0 = arena_hooks->mark();
            const size_t total_rows = static_cast<size_t>(C) * static_cast<size_t>(tile_height);
            const size_t row_count_bytes = checked_bytes(total_rows, sizeof(unsigned long long), "gsplat row counts");
            auto* d_row_counts = reinterpret_cast<unsigned long long*>(arena_hooks->allocate(row_count_bytes));
            LFS_CUDA_CHECK_MSG(cudaMemsetAsync(d_row_counts, 0, row_count_bytes, stream),
                               "gsplat row count zeroing");
            {
                GutProfScope prof_count(GutProfStage::IsectCountScan, stream);
                launch_intersect_count_rows_kernel(
                    means2d, radii, nullptr,
                    C, N, nnz, packed,
                    tile_size, tile_width, tile_height,
                    want_sub_masks, tiles, conics, tile_sub_masks,
                    d_row_counts, tiles_per_gauss_out, stream);
            }
            static_assert(sizeof(unsigned long long) == sizeof(uint64_t));
            std::vector<uint64_t> fallback_row_counts;
            uint64_t* h_row_counts = cache.h_row_counts_pinned;
            if (total_rows > IntersectBufferCache::kPinnedRowCountCap || h_row_counts == nullptr) {
                fallback_row_counts.resize(total_rows);
                h_row_counts = fallback_row_counts.data();
            }
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(h_row_counts, d_row_counts, row_count_bytes, cudaMemcpyDeviceToHost, stream),
                "gsplat row counts readback");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "gsplat row counts sync");
            arena_hooks->rewind(mark0);

            int64_t n_isects = 0;
            for (size_t r = 0; r < total_rows; ++r) {
                n_isects += static_cast<int64_t>(h_row_counts[r]);
            }
            if (auto status = validate_intersection_count(n_isects); !status) {
                throw lfs::Exception(std::move(status).error());
            }
            result.n_isects = n_isects;

            if (n_isects > static_cast<int64_t>(budget)) {
                result.isect_ids = nullptr;
                result.isect_keys32 = nullptr;
                result.flatten_ids = nullptr;
                result.n_sort = 0;
                result.tile_order = nullptr;
                return result;
            }

            if (n_isects == 0) {
                if (isect_offsets != nullptr) {
                    const size_t offset_count = static_cast<size_t>(C) * static_cast<size_t>(n_tiles) + 1u;
                    LFS_CUDA_CHECK_MSG(
                        cudaMemsetAsync(isect_offsets, 0, offset_count * sizeof(int32_t), stream),
                        "gsplat empty arena intersection-offset clear");
                }
                cache.finish_call(0);
                return result;
            }

            // Partition active tile rows into bounded pair bands so radix sort scratch stays small.
            struct RowBand {
                TileRange range{};
                int64_t offset = 0;
                int64_t count = 0;
            };
            constexpr int64_t kBandPairBudget = 8LL << 20;
            std::vector<RowBand> bands;
            int64_t max_band_n = 0;
            if (C == 1 && sort) {
                const uint32_t r_first = (tiles.end == UINT32_MAX) ? 0u : (tiles.begin / tile_width);
                const uint32_t r_last = (tiles.end == UINT32_MAX) ? tile_height : ((tiles.end - 1) / tile_width + 1);
                const uint32_t active_begin = (tiles.end == UINT32_MAX) ? 0u : tiles.begin;
                const uint32_t active_end = (tiles.end == UINT32_MAX) ? n_tiles : tiles.end;

                int64_t running_offset = 0;
                uint32_t band_r_start = r_first;
                int64_t band_acc = 0;
                for (uint32_t r = r_first; r < r_last; ++r) {
                    const int64_t row_n = static_cast<int64_t>(h_row_counts[r]);
                    if (row_n == 0) {
                        if (band_acc > 0) {
                            TileRange tr{
                                std::max(active_begin, band_r_start * tile_width),
                                std::min(active_end, r * tile_width)};
                            bands.push_back({tr, running_offset, band_acc});
                            max_band_n = std::max(max_band_n, band_acc);
                            running_offset += band_acc;
                            band_acc = 0;
                        }
                        band_r_start = r + 1;
                        continue;
                    }
                    if (band_acc > 0 && band_acc + row_n > kBandPairBudget) {
                        TileRange tr{
                            std::max(active_begin, band_r_start * tile_width),
                            std::min(active_end, r * tile_width)};
                        bands.push_back({tr, running_offset, band_acc});
                        max_band_n = std::max(max_band_n, band_acc);
                        running_offset += band_acc;
                        band_r_start = r;
                        band_acc = 0;
                    }
                    band_acc += row_n;
                }
                if (band_acc > 0) {
                    TileRange tr{
                        std::max(active_begin, band_r_start * tile_width),
                        std::min(active_end, r_last * tile_width)};
                    bands.push_back({tr, running_offset, band_acc});
                    max_band_n = std::max(max_band_n, band_acc);
                    running_offset += band_acc;
                }
                LFS_ASSERT_MSG(running_offset == n_isects, "gsplat row band partition mismatch");
                if (bands.size() == 1 && tiles.end == UINT32_MAX) {
                    bands[0].range = TileRange{};
                }
            } else {
                bands.push_back({tiles, 0, n_isects});
                max_band_n = n_isects;
            }

            const bool emit_tile_order =
                use_lpt_tile_order() && isect_offsets != nullptr && C == 1 &&
                tiles.end == UINT32_MAX && n_tiles > 1 && n_isects > 0;

            const size_t out_vals_bytes = checked_bytes(static_cast<size_t>(n_isects), sizeof(int32_t), "gsplat flatten ids");
            const size_t out_keys_bytes = checked_bytes(static_cast<size_t>(n_isects), key_bytes, "gsplat intersection keys");
            const size_t out_tile_order_bytes =
                emit_tile_order ? checked_bytes(static_cast<size_t>(n_tiles), sizeof(int32_t), "gsplat LPT tile order") : 0;

            const uint32_t begin_bit = use_keys32 ? mask_bits : (sort && !packed ? 32u : 0u);
            size_t sort_cub_bytes = 0;
            if (sort) {
                for (const auto& band : bands) {
                    const size_t band_cub =
                        use_keys32
                            ? query_radix_sort_workspace_bytes_u32(
                                  band.count, tile_n_bits, cam_n_bits, begin_bit, stream)
                            : query_radix_sort_workspace_bytes(
                                  band.count, tile_n_bits, cam_n_bits, begin_bit, stream);
                    sort_cub_bytes = std::max(sort_cub_bytes, band_cub);
                }
            }
            const size_t scan_cub_bytes = query_cumsum_workspace_bytes(n_elements, stream);
            const size_t shared_cub_bytes = std::max(sort_cub_bytes, scan_cub_bytes);
            const size_t depth_cub_bytes =
                (sort && !packed) ? query_depth_sort_workspace_bytes(n_elements, stream) : 0u;
            const size_t lpt_cub_bytes =
                emit_tile_order ? query_tile_order_workspace_bytes(n_tiles, stream) : 0u;

            const size_t retained_total =
                align256(out_vals_bytes) + align256(out_keys_bytes) + align256(out_tile_order_bytes);
            const size_t depth_order_buf_bytes =
                (sort && !packed) ? align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) : 0u;
            const size_t depth_temp_peak =
                (sort && !packed)
                    ? (3u * align256(static_cast<size_t>(n_elements) * sizeof(uint32_t)) + align256(depth_cub_bytes))
                    : 0u;
            const size_t band_temp_peak =
                align256(static_cast<size_t>(n_elements) * sizeof(int64_t)) +
                align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) +
                align256(shared_cub_bytes) +
                align256(static_cast<size_t>(max_band_n) * key_bytes) +
                align256(static_cast<size_t>(max_band_n) * sizeof(int32_t));
            const size_t lpt_temp_peak =
                emit_tile_order
                    ? (3u * align256(static_cast<size_t>(n_tiles) * sizeof(uint32_t)) + align256(lpt_cub_bytes))
                    : 0u;
            const size_t scratch_peak = std::max(
                depth_order_buf_bytes + std::max(depth_temp_peak, band_temp_peak),
                lpt_temp_peak);
            if (arena_hooks->reserve) {
                arena_hooks->reserve(retained_total + scratch_peak);
            }

            // Allocate retained outputs contiguously at mark0 (zero copy).
            int32_t* const out_flatten_ids =
                reinterpret_cast<int32_t*>(arena_hooks->allocate(out_vals_bytes));
            uint32_t* const out_keys32 =
                use_keys32 ? reinterpret_cast<uint32_t*>(arena_hooks->allocate(out_keys_bytes)) : nullptr;
            int64_t* const out_keys64 =
                !use_keys32 ? reinterpret_cast<int64_t*>(arena_hooks->allocate(out_keys_bytes)) : nullptr;
            int32_t* const out_tile_order =
                emit_tile_order ? reinterpret_cast<int32_t*>(arena_hooks->allocate(out_tile_order_bytes)) : nullptr;
            if (arena_hooks->retain_outputs && arena_hooks->retain_current) {
                arena_hooks->retain_current();
            }

            const size_t scratch_base = arena_hooks->mark();

            // Stage A: global depth pre-sort (temp arrays immediately reclaimed via rewind).
            const int32_t* depth_order = nullptr;
            if (sort && !packed) {
                GutProfScope prof_depth(GutProfStage::IsectDepthSort, stream);
                const size_t elem_i32_bytes = static_cast<size_t>(n_elements) * sizeof(int32_t);
                int32_t* const depth_order_buf =
                    reinterpret_cast<int32_t*>(arena_hooks->allocate(elem_i32_bytes));
                const size_t after_order = arena_hooks->mark();
                auto* const d_keys_a = reinterpret_cast<uint32_t*>(arena_hooks->allocate(elem_i32_bytes));
                auto* const d_keys_b = reinterpret_cast<uint32_t*>(arena_hooks->allocate(elem_i32_bytes));
                auto* const d_vals_b = reinterpret_cast<int32_t*>(arena_hooks->allocate(elem_i32_bytes));
                void* const d_cub_depth =
                    depth_cub_bytes > 0 ? arena_hooks->allocate(depth_cub_bytes) : nullptr;
                const int32_t* const sorted_order = sort_by_depth(
                    depths, n_elements, d_keys_a, d_keys_b, depth_order_buf, d_vals_b, stream,
                    radii, d_cub_depth, depth_cub_bytes);
                if (sorted_order == d_vals_b) {
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(depth_order_buf, d_vals_b, elem_i32_bytes,
                                        cudaMemcpyDeviceToDevice, stream),
                        "gsplat depth order copy");
                }
                depth_order = depth_order_buf;
                arena_hooks->rewind(after_order);
            }

            // Stage B: band-by-band intersection fill + radix sort directly into output slices.
            {
                GutProfScope prof_fill(GutProfStage::IsectFillSort, stream);
                auto* const d_cum_tiles = reinterpret_cast<int64_t*>(
                    arena_hooks->allocate(static_cast<size_t>(n_elements) * sizeof(int64_t)));
                auto* const d_band_counts = reinterpret_cast<int32_t*>(
                    arena_hooks->allocate(static_cast<size_t>(n_elements) * sizeof(int32_t)));
                void* const d_cub_ws =
                    shared_cub_bytes > 0 ? arena_hooks->allocate(shared_cub_bytes) : nullptr;
                void* const band_keys_in = arena_hooks->allocate(static_cast<size_t>(max_band_n) * key_bytes);
                auto* const band_vals_in = reinterpret_cast<int32_t*>(
                    arena_hooks->allocate(static_cast<size_t>(max_band_n) * sizeof(int32_t)));

                for (const auto& band : bands) {
                    launch_intersect_tile_kernel(
                        means2d, radii, depths,
                        nullptr, nullptr,
                        C, N, nnz, packed,
                        tile_size, tile_width, tile_height,
                        nullptr,
                        d_band_counts,
                        nullptr, nullptr,
                        stream, -1, band.range, depth_order, conics, tile_sub_masks);
                    compute_cumsum_gpu(d_band_counts, d_cum_tiles, n_elements, stream,
                                       d_cub_ws, shared_cub_bytes);

                    uint32_t* const band_k32 = use_keys32 ? static_cast<uint32_t*>(band_keys_in) : nullptr;
                    int64_t* const band_k64 = !use_keys32 ? static_cast<int64_t*>(band_keys_in) : nullptr;
                    launch_intersect_tile_kernel(
                        means2d, radii, depths,
                        nullptr, nullptr,
                        C, N, nnz, packed,
                        tile_size, tile_width, tile_height,
                        d_cum_tiles,
                        nullptr,
                        band_k64,
                        band_vals_in,
                        stream, band.count, band.range, depth_order, conics,
                        tile_sub_masks,
                        band_k32,
                        mask_bits);

                    if (sort) {
                        size_t dummy_ws = shared_cub_bytes;
                        int64_t dummy_n = band.count;
                        uint32_t dummy_end = 0;
                        if (use_keys32) {
                            uint32_t* k_out = nullptr;
                            int32_t* v_out = nullptr;
                            radix_sort_double_buffer_u32(
                                band.count, tile_n_bits, cam_n_bits, mask_bits,
                                band_k32, band_vals_in,
                                out_keys32 + band.offset, out_flatten_ids + band.offset,
                                &k_out, &v_out,
                                dummy_ws, dummy_n, dummy_end,
                                stream, d_cub_ws, shared_cub_bytes);
                            if (k_out == band_k32) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_keys32 + band.offset, band_k32,
                                                    static_cast<size_t>(band.count) * sizeof(uint32_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat band sorted u32 keys copy");
                            }
                            if (v_out == band_vals_in) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_flatten_ids + band.offset, band_vals_in,
                                                    static_cast<size_t>(band.count) * sizeof(int32_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat band sorted flatten ids copy");
                            }
                        } else {
                            int64_t* k_out = nullptr;
                            int32_t* v_out = nullptr;
                            radix_sort_double_buffer(
                                band.count, tile_n_bits, cam_n_bits,
                                depth_order != nullptr ? 32u : 0u,
                                band_k64, band_vals_in,
                                out_keys64 + band.offset, out_flatten_ids + band.offset,
                                &k_out, &v_out,
                                dummy_ws, dummy_n, dummy_end,
                                stream, d_cub_ws, shared_cub_bytes);
                            if (k_out == band_k64) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_keys64 + band.offset, band_k64,
                                                    static_cast<size_t>(band.count) * sizeof(int64_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat band sorted keys copy");
                            }
                            if (v_out == band_vals_in) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_flatten_ids + band.offset, band_vals_in,
                                                    static_cast<size_t>(band.count) * sizeof(int32_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat band sorted flatten ids copy");
                            }
                        }
                    } else {
                        if (use_keys32) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemcpyAsync(out_keys32 + band.offset, band_k32,
                                                static_cast<size_t>(band.count) * sizeof(uint32_t),
                                                cudaMemcpyDeviceToDevice, stream),
                                "gsplat band u32 keys copy");
                        } else {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemcpyAsync(out_keys64 + band.offset, band_k64,
                                                static_cast<size_t>(band.count) * sizeof(int64_t),
                                                cudaMemcpyDeviceToDevice, stream),
                                "gsplat band keys copy");
                        }
                        LFS_CUDA_CHECK_MSG(
                            cudaMemcpyAsync(out_flatten_ids + band.offset, band_vals_in,
                                            static_cast<size_t>(band.count) * sizeof(int32_t),
                                            cudaMemcpyDeviceToDevice, stream),
                            "gsplat band flatten ids copy");
                    }
                }

                if (isect_offsets != nullptr) {
                    if (use_keys32) {
                        launch_intersect_offset_u32_kernel(
                            out_keys32, static_cast<uint32_t>(n_isects),
                            C, tile_width, tile_height, mask_bits,
                            isect_offsets, stream);
                    } else {
                        intersect_offset(
                            out_keys64, static_cast<int32_t>(n_isects),
                            C, tile_width, tile_height,
                            isect_offsets, stream);
                    }
                }
            }

            result.isect_keys32 = out_keys32;
            result.isect_ids = out_keys64;
            result.flatten_ids = out_flatten_ids;
            result.n_sort = static_cast<int32_t>(n_isects);
            result.tile_order = nullptr;

            if (emit_tile_order) {
                arena_hooks->rewind(scratch_base);
                const size_t tile_u32_bytes = static_cast<size_t>(n_tiles) * sizeof(uint32_t);
                auto* const t_keys_a = reinterpret_cast<uint32_t*>(arena_hooks->allocate(tile_u32_bytes));
                auto* const t_keys_b = reinterpret_cast<uint32_t*>(arena_hooks->allocate(tile_u32_bytes));
                auto* const t_vals_b = reinterpret_cast<int32_t*>(arena_hooks->allocate(tile_u32_bytes));
                void* const lpt_cub_ws =
                    lpt_cub_bytes > 0 ? arena_hooks->allocate(lpt_cub_bytes) : nullptr;
                const int32_t* const sorted_tiles = sort_tiles_by_count_descending(
                    isect_offsets, n_tiles,
                    t_keys_a, t_keys_b, out_tile_order, t_vals_b,
                    stream, lpt_cub_ws, lpt_cub_bytes);
                if (sorted_tiles == t_vals_b) {
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(out_tile_order, t_vals_b, tile_u32_bytes,
                                        cudaMemcpyDeviceToDevice, stream),
                        "gsplat LPT tile order copy");
                }
                result.tile_order = out_tile_order;
            }

            arena_hooks->rewind(scratch_base);
            GutSubstageProfiler::instance().sample_tiles(isect_offsets, n_tiles, n_isects, stream);
            cache.finish_call(n_isects);
            return result;
        }

        cache.begin_call(n_elements, stream);
        if (cache.raw_pair_budget == 0 || ((cache.call_count - 1) & 31u) == 0) {
            // Training state grows in place as the model densifies, so the
            // budget follows current free VRAM (plus the pair buffers this
            // cache already holds) instead of the first call's.
            size_t free_bytes = 0, total_bytes = 0;
            LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes), "gsplat pair budget");
            // 24 bytes/pair for the two key/value sets; reserve additional
            // space for CUB, forward/backward tensors and the optimizer.
            cache.raw_pair_budget = std::max<size_t>(
                1, std::min<size_t>(INT32_MAX, (free_bytes + cache.pair_committed_bytes()) / 64));
        }
        cache.pair_budget = cache.raw_pair_budget;
        if (const auto value = lfs::core::environment::value("LFS_GSPLAT_PAIR_BUDGET")) {
            const auto requested = lfs::core::environment::unsigned_integer<size_t>(*value);
            if (requested && *requested > 0) {
                cache.pair_budget = std::min(cache.pair_budget, *requested);
            }
        }
        // A whole tile is indivisible and has at most C*N pairs. Only a
        // one-tile leaf may exceed the target, so tiny test budgets still
        // exercise every split even when most Gaussians are invisible.
        const bool single_tile = n_tiles == 1 || (tiles.end != UINT32_MAX && tiles.end - tiles.begin == 1);
        const size_t budget = std::min<size_t>(INT32_MAX, single_tile
                                                              ? std::max<size_t>(n_elements, cache.pair_budget)
                                                              : cache.pair_budget);

        // Two-stage sort: order the elements by depth once, emit their pairs
        // in that order, then sort the pairs by camera and tile only. The
        // radix sort is stable, so each tile keeps the depth order the full key
        // would give.
        const int32_t* depth_order = nullptr;
        if (sort && !packed) {
            GutProfScope prof_depth(GutProfStage::IsectDepthSort, stream);
            uint32_t* buffers = cache.depth_order_buffers(n_elements);
            depth_order = sort_by_depth(
                depths, n_elements, buffers, buffers + n_elements,
                reinterpret_cast<int32_t*>(buffers + 2 * size_t{n_elements}),
                reinterpret_cast<int32_t*>(buffers + 3 * size_t{n_elements}), stream,
                radii);
        }

        int64_t* d_cum_tiles = nullptr;
        {
            GutProfScope prof_count(GutProfStage::IsectCountScan, stream);
            launch_intersect_tile_kernel(
                means2d, radii, depths,
                nullptr, nullptr,
                C, N, nnz, packed,
                tile_size, tile_width, tile_height,
                nullptr,
                tiles_per_gauss_out,
                nullptr, nullptr,
                stream, -1, tiles, depth_order, conics, tile_sub_masks);

            cache.ensure_cum_tiles(n_elements);
            d_cum_tiles = cache.cum_tiles.as<int64_t>();
            compute_cumsum_gpu(tiles_per_gauss_out, d_cum_tiles, n_elements, stream);
        }

        LFS_ASSERT_MSG(cache.h_n_isects_pinned != nullptr,
                       "gsplat intersection cache missing pinned n_isects slot");

        (void)before_count_wait;
        const uint32_t subs =
            (tile_size % kCullSubTile == 0) ? (tile_size / kCullSubTile) : 0u;
        const uint32_t mask_bits = subs * subs;
        const bool want_sub_masks = depth_order != nullptr && conics != nullptr &&
                                    tile_keys_fit_sub_masks(tile_size);
        const bool use_keys32 = want_sub_masks && use_packed_keys32() && mask_bits > 0u &&
                                (mask_bits + tile_n_bits + cam_n_bits <= 32u);
        const size_t key_bytes = use_keys32 ? sizeof(uint32_t) : sizeof(int64_t);
        cache.last_key_bytes = key_bytes;

        auto drain_count = [&]() {
            if (cache.n_isects_ready_event) {
                LFS_CUDA_CHECK_MSG(
                    cudaEventSynchronize(cache.n_isects_ready_event),
                    "gsplat n_isects event wait");
            } else {
                LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream),
                                   "gsplat intersection-count stream sync");
            }
            const int64_t n = *cache.h_n_isects_pinned;
            if (auto status = validate_intersection_count(n); !status) {
                throw lfs::Exception(std::move(status).error());
            }
            return n;
        };

        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(cache.h_n_isects_pinned, d_cum_tiles + n_elements - 1,
                            sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
            "gsplat intersection-count readback");
        if (cache.n_isects_ready_event) {
            LFS_CUDA_CHECK_MSG(
                cudaEventRecord(cache.n_isects_ready_event, stream),
                "gsplat n_isects event record");
        }

        auto fill_and_sort_capacity = [&](const size_t sort_n) {
            cache.ensure_isect_buffers(sort_n, key_bytes);
            cache.ensure_sort_buffers(sort_n, stream, key_bytes);
            launch_intersect_tile_kernel(
                means2d, radii, depths,
                nullptr, nullptr,
                C, N, nnz, packed,
                tile_size, tile_width, tile_height,
                d_cum_tiles,
                nullptr,
                use_keys32 ? nullptr : cache.isect_ids(),
                cache.flatten_ids(),
                stream, static_cast<int64_t>(sort_n), tiles, depth_order, conics,
                tile_sub_masks,
                use_keys32 ? cache.isect_keys32() : nullptr,
                mask_bits);

            if (use_keys32) {
                uint32_t* keys32_out = cache.isect_keys32();
                int32_t* vals_out = cache.flatten_ids();
                if (sort && sort_n > 0) {
                    try {
                        radix_sort_double_buffer_u32(
                            static_cast<int64_t>(sort_n), tile_n_bits, cam_n_bits, mask_bits,
                            cache.isect_keys32(), cache.flatten_ids(),
                            cache.sorted_isect_keys32(), cache.sorted_flatten_ids(),
                            &keys32_out, &vals_out,
                            cache.cub_sort_ws_bytes, cache.cub_sort_n, cache.cub_sort_end_bit,
                            stream);
                    } catch (...) {
                        cache.record_sort_use(stream);
                        throw;
                    }
                    cache.record_sort_use(stream);
                }
                result.isect_keys32 = keys32_out;
                result.isect_ids = nullptr;
                result.flatten_ids = vals_out;
                result.n_sort = static_cast<int32_t>(sort_n);
                result.sub_tile_masks = true;
                return;
            }

            int64_t* keys_out = cache.isect_ids();
            int32_t* vals_out = cache.flatten_ids();
            if (sort && sort_n > 0) {
                try {
                    radix_sort_double_buffer(
                        static_cast<int64_t>(sort_n), tile_n_bits, cam_n_bits,
                        depth_order != nullptr ? 32u : 0u,
                        cache.isect_ids(), cache.flatten_ids(),
                        cache.sorted_isect_ids(), cache.sorted_flatten_ids(),
                        &keys_out, &vals_out,
                        cache.cub_sort_ws_bytes, cache.cub_sort_n, cache.cub_sort_end_bit,
                        stream);
                } catch (...) {
                    cache.record_sort_use(stream);
                    throw;
                }
                cache.record_sort_use(stream);
            }
            result.isect_keys32 = nullptr;
            result.isect_ids = keys_out;
            result.flatten_ids = vals_out;
            result.n_sort = static_cast<int32_t>(sort_n);
            // Mirrors the intersect kernel's choice of what the low key bits hold.
            result.sub_tile_masks = depth_order != nullptr && conics != nullptr &&
                                    tile_keys_fit_sub_masks(tile_size);
        };

        auto launch_offsets = [&]() {
            result.tile_order = nullptr;
            if (!isect_offsets) {
                return;
            }
            if (result.isect_keys32 != nullptr) {
                launch_intersect_offset_u32_kernel(
                    result.isect_keys32,
                    result.n_sort < 0 ? 0u : static_cast<uint32_t>(result.n_sort),
                    C, tile_width, tile_height, mask_bits,
                    isect_offsets, stream);
            } else {
                intersect_offset(
                    result.isect_ids, result.n_sort,
                    C, tile_width, tile_height,
                    isect_offsets, stream);
            }
            if (use_lpt_tile_order() && C == 1 && tiles.end == UINT32_MAX &&
                n_tiles > 1 && result.n_sort > 0) {
                uint32_t* t_buf = cache.tile_order_buffers(n_tiles);
                result.tile_order = sort_tiles_by_count_descending(
                    isect_offsets, n_tiles,
                    t_buf, t_buf + n_tiles,
                    reinterpret_cast<int32_t*>(t_buf + 2 * size_t{n_tiles}),
                    reinterpret_cast<int32_t*>(t_buf + 3 * size_t{n_tiles}),
                    stream);
            }
        };

        const int64_t n_isects = drain_count();
        result.n_isects = n_isects;
        if (n_isects > static_cast<int64_t>(budget)) {
            // The caller subdivides whole tiles. Never accept a truncated
            // speculative fill or allocate the full-frame pair list.
            result.isect_ids = nullptr;
            result.isect_keys32 = nullptr;
            result.flatten_ids = nullptr;
            result.n_sort = 0;
            result.tile_order = nullptr;
            return result;
        }
        if (n_isects == 0) {
            cache.finish_call(n_isects);
            launch_offsets();
            return result;
        }
        {
            GutProfScope prof_fill(GutProfStage::IsectFillSort, stream);
            fill_and_sort_capacity(static_cast<size_t>(n_isects));
            launch_offsets();
        }
        GutSubstageProfiler::instance().sample_tiles(isect_offsets, n_tiles, n_isects, stream);
        cache.finish_call(n_isects);
        return result;
    }

    void intersect_offset(
        const int64_t* isect_ids,
        int32_t n_isects,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* isect_offsets,
        cudaStream_t stream) {
        const uint32_t n_keys = n_isects < 0 ? 0u : static_cast<uint32_t>(n_isects);
        if (n_keys == 0) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(isect_offsets, 0,
                                (static_cast<size_t>(C) * tile_height * tile_width + 1u) *
                                    sizeof(int32_t),
                                stream),
                "gsplat empty intersection-offset output");
            return;
        }

        launch_intersect_offset_kernel(
            isect_ids, n_keys,
            C, tile_width, tile_height,
            isect_offsets, stream);
    }

} // namespace gsplat_lfs
