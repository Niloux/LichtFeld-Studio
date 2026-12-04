/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "TsdfFusion.h"
#include "Cameras.cuh"
#include "ViewProject.h"
#include "core/cuda_error.hpp"
#include "core/tensor/internal/cub_workspace.hpp"
#include <cub/device/device_radix_sort.cuh>
#include <cub/device/device_select.cuh>

namespace gsplat_lfs {
    namespace {
        constexpr uint32_t kThreads = 256;
        constexpr uint32_t kVerticesPerThread = 64;
        constexpr uint32_t kNoBlock = ~uint32_t{0};
        // Keep a view that sees a vertex at all from dropping to nothing, and depth noise on a
        // very close view from taking over.
        constexpr float kColorMinDistance = 0.5f;
        // How far past a surface a depth may lie and still be taken for it, as a multiple of the
        // depth band. A depth in front is an occluder and says nothing about the surface; a depth
        // behind is the mesh and the splats disagreeing about where the surface is, and the photo
        // still holds its color. The multiple keeps a hole in the splats from taking the background.
        constexpr float kBehindTolerance = 2.f;

        __device__ __forceinline__ uint64_t encode_key(const int x, const int y, const int z) {
            return static_cast<uint64_t>(x + kTsdfKeyOffset) |
                   (static_cast<uint64_t>(y + kTsdfKeyOffset) << kTsdfKeyBits) |
                   (static_cast<uint64_t>(z + kTsdfKeyOffset) << (2 * kTsdfKeyBits));
        }

        __device__ __forceinline__ glm::ivec3 decode_key(const uint64_t key) {
            const uint64_t mask = (uint64_t{1} << kTsdfKeyBits) - 1;
            return {static_cast<int>(key & mask) - kTsdfKeyOffset,
                    static_cast<int>((key >> kTsdfKeyBits) & mask) - kTsdfKeyOffset,
                    static_cast<int>((key >> (2 * kTsdfKeyBits)) & mask) - kTsdfKeyOffset};
        }

        // A pixel's footprint and depth noise grow with range, so close views win where they exist.
        __device__ __forceinline__ float view_weight(const TsdfGrid& grid, const float range) {
            if (grid.full_weight_range <= 0.f)
                return 1.f;
            const float ratio = fminf(grid.full_weight_range / range, 1.f);
            return ratio * ratio;
        }

        // How far a depth sample speaks for. Where neighbouring pixels differ in depth by more than
        // the band, the samples are further apart than the band is wide and the voxels between them
        // are never touched: the hole. The neighbour difference is that spacing, so the band follows
        // it. Pixels without a surface say nothing about it and are skipped.
        __device__ __forceinline__ float band_at(const TsdfGrid& grid, const float* depth, const uint32_t pixel,
                                                 const uint32_t width, const uint32_t height, const float range) {
            if (grid.trunc_gradient <= 0.f || !(range > 0.f))
                return grid.trunc;
            const uint32_t x = pixel % width, y = pixel / width;
            float step = 0.f;
            const auto keep = [&](const uint32_t at) {
                const float d = depth[at];
                if (d > 0.f)
                    step = fmaxf(step, fabsf(d - range));
            };
            if (x + 1 < width)
                keep(pixel + 1);
            if (x > 0)
                keep(pixel - 1);
            if (y + 1 < height)
                keep(pixel + width);
            if (y > 0)
                keep(pixel - width);
            const float band = fmaxf(grid.trunc, grid.trunc_gradient * step);
            return grid.trunc_cap > 0.f ? fminf(band, grid.trunc_cap) : band;
        }

        __global__ void touch_kernel(const float* depth, const float* rays, const TsdfView view, const TsdfGrid grid,
                                     const uint32_t reach, const uint64_t first_sample, const uint64_t sample_count,
                                     uint64_t* keys) {
            const uint32_t half_w = (view.width + 1) / 2;
            const uint64_t local = blockIdx.x * blockDim.x + threadIdx.x;
            if (local >= sample_count)
                return;
            const uint64_t i = first_sample + local;
            const uint32_t pixel = (i / half_w) * 2 * view.width + (i % half_w) * 2;
            const float d = depth[pixel];
            const float* m = view.viewmat;
            const float block_size = grid.voxel * static_cast<float>(grid.block);
            // Every block across the band, not only its ends: a band wider than a block would leave
            // the blocks between the ends untouched.
            const float band = band_at(grid, depth, pixel, view.width, view.height, d);
            const float stride_along = fminf(block_size, band);
            const int span = static_cast<int>(ceilf(band / stride_along));
            const uint32_t out_stride = 2 * reach + 1;
            for (int k = -static_cast<int>(reach); k <= static_cast<int>(reach); ++k) {
                uint64_t key = kTsdfNoKey;
                if (abs(k) <= span && d > 0.f && (grid.max_range <= 0.f || d <= grid.max_range)) {
                    const float along = d + static_cast<float>(k) * stride_along;
                    const float px = rays[3 * pixel] * along - m[3];
                    const float py = rays[3 * pixel + 1] * along - m[7];
                    const float pz = rays[3 * pixel + 2] * along - m[11];
                    // World = R^T (p - t).
                    const float wx = m[0] * px + m[4] * py + m[8] * pz;
                    const float wy = m[1] * px + m[5] * py + m[9] * pz;
                    const float wz = m[2] * px + m[6] * py + m[10] * pz;
                    if (isfinite(wx) && isfinite(wy) && isfinite(wz)) {
                        key = encode_key(static_cast<int>(floorf(wx / block_size)), static_cast<int>(floorf(wy / block_size)),
                                         static_cast<int>(floorf(wz / block_size)));
                    }
                }
                keys[local * out_stride + static_cast<uint32_t>(k + static_cast<int>(reach))] = key;
            }
        }

        __global__ void raw_bounds_kernel(const float* depth, const uint32_t width, const uint32_t height, float* low, float* high) {
            const uint32_t tiles_x = tsdf_tile_count(width);
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= tiles_x * tsdf_tile_count(height))
                return;
            const uint32_t x0 = (i % tiles_x) * kTsdfTilePixels, y0 = (i / tiles_x) * kTsdfTilePixels;
            float lo = INFINITY, hi = -INFINITY;
            for (uint32_t y = y0; y < min(y0 + kTsdfTilePixels, height); ++y) {
                for (uint32_t x = x0; x < min(x0 + kTsdfTilePixels, width); ++x) {
                    const float d = depth[y * width + x];
                    if (d > 0.f) {
                        lo = fminf(lo, d);
                        hi = fmaxf(hi, d);
                    }
                }
            }
            low[i] = lo;
            high[i] = hi;
        }

        __global__ void dilate_bounds_kernel(const float* raw_low, const float* raw_high, const uint32_t tiles_x, const uint32_t tiles_y, float* low, float* high) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= tiles_x * tiles_y)
                return;
            const int tx = static_cast<int>(i % tiles_x), ty = static_cast<int>(i / tiles_x);
            float lo = INFINITY, hi = -INFINITY;
            for (int y = max(ty - 1, 0); y <= min(ty + 1, static_cast<int>(tiles_y) - 1); ++y) {
                for (int x = max(tx - 1, 0); x <= min(tx + 1, static_cast<int>(tiles_x) - 1); ++x) {
                    lo = fminf(lo, raw_low[y * tiles_x + x]);
                    hi = fmaxf(hi, raw_high[y * tiles_x + x]);
                }
            }
            low[i] = lo;
            high[i] = hi;
        }

        __global__ void classify_kernel(const uint64_t* block_keys, const uint32_t block_count, const TsdfView view, const TsdfGrid grid,
                                        const float* low, const float* high, float* carve, uint32_t* near_blocks, uint32_t* near_count) {
            const uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
            if (b >= block_count)
                return;
            const float block_size = grid.voxel * static_cast<float>(grid.block);
            const float radius = 0.8660254f * block_size;
            // The loosest band the grid can open: pruning by a narrower one would discard the voxels
            // a widened band exists to fill.
            const float band = tsdf_widest_band(grid);
            const glm::ivec3 ijk = decode_key(block_keys[b]);
            const glm::fvec3 center((static_cast<float>(ijk.x) + 0.5f) * block_size, (static_cast<float>(ijk.y) + 0.5f) * block_size,
                                    (static_cast<float>(ijk.z) + 0.5f) * block_size);
            const RollingShutterParameters readout = readout_of(view);
            Pixel pixel;
            with_model(view, [&](const auto& model) { pixel = project(model, view, readout, center); });
            if (!pixel.valid)
                return;
            const uint32_t tile = (pixel.y / kTsdfTilePixels) * tsdf_tile_count(view.width) + pixel.x / kTsdfTilePixels;
            const float block_low = low[tile], block_high = high[tile];
            const bool seen = block_high >= block_low;
            const float focal = view.model == CameraModelType::EQUIRECTANGULAR
                                    ? static_cast<float>(view.width) / 6.2831853f
                                    : fmaxf(view.fx, view.fy);
            const bool spans_tiles = focal * radius / pixel.range > static_cast<float>(kTsdfTilePixels);
            const bool behind = !spans_tiles && seen && pixel.range - radius > block_high + band;
            const bool front = !spans_tiles && seen && pixel.range + radius < block_low - band;
            if (front)
                carve[b] += view_weight(grid, pixel.range);
            if ((seen || spans_tiles) && !behind && !front)
                near_blocks[atomicAdd(near_count, 1u)] = b;
        }

        __global__ void integrate_kernel(const uint64_t* block_keys, const uint32_t* near_blocks, const uint32_t near_count,
                                         const TsdfView view, const TsdfGrid grid, const float* depth,
                                         float* sum, float* weight, uint16_t* views) {
            const uint32_t n = blockIdx.x * blockDim.x + threadIdx.x;
            if (n >= near_count)
                return;
            const uint32_t b = near_blocks[n];
            const glm::ivec3 ijk = decode_key(block_keys[b]);
            const uint32_t side = grid.block;
            const uint64_t first = static_cast<uint64_t>(b) * side * side * side;
            const RollingShutterParameters readout = readout_of(view);
            with_model(view, [&](const auto& model) {
                for (uint32_t i = 0; i < side * side * side; ++i) {
                    // Voxel keys run x fastest, as tsdf_collect_voxels decodes them.
                    const int lx = static_cast<int>(i % side), ly = static_cast<int>((i / side) % side), lz = static_cast<int>(i / (side * side));
                    const glm::fvec3 world(static_cast<float>(ijk.x * static_cast<int>(side) + lx) * grid.voxel,
                                           static_cast<float>(ijk.y * static_cast<int>(side) + ly) * grid.voxel,
                                           static_cast<float>(ijk.z * static_cast<int>(side) + lz) * grid.voxel);
                    const Pixel pixel = project(model, view, readout, world);
                    if (!pixel.valid)
                        continue;
                    const float measured = depth[pixel.y * view.width + pixel.x];
                    const float sdf = measured - pixel.range;
                    const float band = band_at(grid, depth, pixel.y * view.width + pixel.x, view.width, view.height, measured);
                    if (!(measured > 0.f) || !(sdf > -band))
                        continue;
                    const float w = view_weight(grid, pixel.range);
                    sum[first + i] += w * fminf(sdf / band, 1.f);
                    weight[first + i] += w;
                    views[first + i] += 1;
                }
            });
        }

        __device__ __forceinline__ uint32_t find_block(const uint64_t* block_keys, const uint32_t block_count, const uint64_t key) {
            uint32_t low = 0, high = block_count;
            while (low < high) {
                const uint32_t middle = low + (high - low) / 2;
                if (block_keys[middle] < key)
                    low = middle + 1;
                else
                    high = middle;
            }
            return low < block_count && block_keys[low] == key ? low : kNoBlock;
        }

        // Tally slots of the diagnostic path; see tsdf_collect_voxels.
        constexpr uint32_t kTallyConsidered = 0;
        constexpr uint32_t kTallyFewViews = 1;
        constexpr uint32_t kTallyOutOfBand = 2;
        constexpr uint32_t kTallyNoSignChange = 3;
        constexpr uint32_t kTallyEmitted = 4;
        constexpr uint32_t kTallySlots = 5;

        __global__ void collect_kernel(const uint64_t* block_keys, const uint32_t block_count, const uint32_t first_block, const uint32_t last_block,
                                       const TsdfGrid grid, const float* sum, const float* weight, const uint16_t* views, const float* carve,
                                       const uint32_t min_views, uint64_t* keys, float* tsdf, uint64_t* counter, uint64_t* reasons) {
            // Counted per block in shared memory, so the diagnostic run stays cheap when it is on.
            __shared__ unsigned long long tally[kTallySlots];
            if (reasons != nullptr) {
                if (threadIdx.x < kTallySlots)
                    tally[threadIdx.x] = 0;
                __syncthreads();
            }
            const uint32_t b = first_block + blockIdx.x * blockDim.x + threadIdx.x;
            if (b < last_block) {
                const glm::ivec3 ijk = decode_key(block_keys[b]);
                const uint32_t side = grid.block;
                const uint32_t voxels = side * side * side;
                // 0 when the value is usable, else the tally slot that rejected it.
                const auto read = [&](const uint32_t block, const uint32_t i, float& value) {
                    const uint64_t at = static_cast<uint64_t>(block) * voxels + i;
                    if (views[at] < min_views)
                        return kTallyFewViews;
                    value = (sum[at] + carve[block]) / fmaxf(weight[at] + carve[block], 1e-6f);
                    return fabsf(value) < 1.f ? 0u : kTallyOutOfBand;
                };
                // Found on first use: most blocks' voxels never look across a face.
                uint32_t faces[6] = {kNoBlock, kNoBlock, kNoBlock, kNoBlock, kNoBlock, kNoBlock};
                bool looked[6] = {};
                const uint32_t stride[3] = {1, side, side * side};
                const auto opposite = [&](const uint32_t i, const uint32_t local, const int axis, const bool up, const float value) {
                    uint32_t block = b, neighbor;
                    if (up ? local + 1 < side : local > 0) {
                        neighbor = up ? i + stride[axis] : i - stride[axis];
                    } else {
                        const int face = 2 * axis + (up ? 1 : 0);
                        if (!looked[face]) {
                            looked[face] = true;
                            glm::ivec3 next = ijk;
                            next[axis] += up ? 1 : -1;
                            faces[face] = find_block(block_keys, block_count, encode_key(next.x, next.y, next.z));
                        }
                        block = faces[face];
                        if (block == kNoBlock)
                            return false;
                        neighbor = up ? i - (side - 1) * stride[axis] : i + (side - 1) * stride[axis];
                    }
                    float other = 0.f;
                    return read(block, neighbor, other) == 0u && (other < 0.f) != (value < 0.f);
                };
                for (uint32_t i = 0; i < voxels; ++i) {
                    float value = 0.f;
                    const uint32_t code = read(b, i, value);
                    if (reasons != nullptr)
                        atomicAdd(&tally[kTallyConsidered], 1ull);
                    if (code != 0u) {
                        if (reasons != nullptr)
                            atomicAdd(&tally[code], 1ull);
                        continue;
                    }
                    const uint32_t lx = i % side, ly = (i / side) % side, lz = i / (side * side);
                    if (!opposite(i, lx, 0, true, value) && !opposite(i, lx, 0, false, value) && !opposite(i, ly, 1, true, value) &&
                        !opposite(i, ly, 1, false, value) && !opposite(i, lz, 2, true, value) && !opposite(i, lz, 2, false, value)) {
                        if (reasons != nullptr)
                            atomicAdd(&tally[kTallyNoSignChange], 1ull);
                        continue;
                    }
                    const uint64_t slot = atomicAdd(reinterpret_cast<unsigned long long*>(counter), 1ull);
                    if (keys != nullptr) {
                        const int side_i = static_cast<int>(side);
                        keys[slot] = encode_key(ijk.x * side_i + static_cast<int>(lx), ijk.y * side_i + static_cast<int>(ly), ijk.z * side_i + static_cast<int>(lz));
                        tsdf[slot] = value;
                    }
                    if (reasons != nullptr)
                        atomicAdd(&tally[kTallyEmitted], 1ull);
                }
            }
            if (reasons != nullptr) {
                __syncthreads();
                if (threadIdx.x < kTallySlots)
                    atomicAdd(reinterpret_cast<unsigned long long*>(reasons + threadIdx.x), tally[threadIdx.x]);
            }
        }

        __global__ void color_kernel(const float* vertices, const uint32_t vertex_count, const TsdfView view, const float* depth,
                                     const float* photo, const float tolerance, float* color_sum, float* color_weight) {
            const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * kVerticesPerThread;
            if (first >= vertex_count)
                return;
            const uint32_t pixels = view.width * view.height;
            const RollingShutterParameters readout = readout_of(view);
            const float* m = view.viewmat;
            // Center = -R^T t. The middle of the readout is close enough for a weight.
            const glm::fvec3 center(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                                    -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
            with_model(view, [&](const auto& model) {
                for (uint32_t v = first; v < min(first + kVerticesPerThread, vertex_count); ++v) {
                    const glm::fvec3 point(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2]);
                    const Pixel pixel = project(model, view, readout, point);
                    if (!pixel.valid)
                        continue;
                    const uint32_t at = pixel.y * view.width + pixel.x;
                    const float measured = depth[at];
                    if (!(measured > 0.f) || !(fabsf(measured - pixel.range) < tolerance))
                        continue;
                    const float w = 1.f / fmaxf(glm::length(center - point), kColorMinDistance);
                    for (uint32_t c = 0; c < 3; ++c)
                        color_sum[3 * v + c] += w * photo[c * pixels + at];
                    color_weight[v] += w;
                }
            });
        }

        // Averages valid pixels of each channel along one axis, weighted by a triangle of the given radius.
        __global__ void blur_pass_kernel(const float* source, const float* source_weight, const uint32_t width, const uint32_t height,
                                         const int radius, const bool along_x, float* target, float* target_weight) {
            const uint32_t pixels = width * height;
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= pixels)
                return;
            const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
            float sum[3] = {0.f, 0.f, 0.f}, total = 0.f;
            for (int k = -radius; k <= radius; ++k) {
                const int sx = along_x ? x + k : x, sy = along_x ? y : y + k;
                if (sx < 0 || sy < 0 || sx >= static_cast<int>(width) || sy >= static_cast<int>(height))
                    continue;
                const uint32_t at = static_cast<uint32_t>(sy) * width + static_cast<uint32_t>(sx);
                const float w = static_cast<float>(radius + 1 - abs(k)) * source_weight[at];
                total += w;
                for (uint32_t c = 0; c < 3; ++c)
                    sum[c] += w * source[c * pixels + at];
            }
            for (uint32_t c = 0; c < 3; ++c)
                target[c * pixels + i] = total > 0.f ? sum[c] / total : 0.f;
            target_weight[i] = total > 0.f ? total / static_cast<float>((radius + 1) * (radius + 1)) : 0.f;
        }

        __global__ void valid_pixels_kernel(const float* depth, const uint32_t pixels, float* weight) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < pixels)
                weight[i] = depth[i] > 0.f ? 1.f : 0.f;
        }

        // The bilinear sample of an image [3, H, W] around pixel at.
        __device__ __forceinline__ void sample_bilinear(const float* image, const uint32_t pixels, const uint32_t at, const uint32_t width, const float fx, const float fy, float* value) {
            for (uint32_t c = 0; c < 3; ++c) {
                const float* p = image + c * pixels + at;
                value[c] = (1.f - fy) * ((1.f - fx) * p[0] + fx * p[1]) + fy * ((1.f - fx) * p[width] + fx * p[width + 1]);
            }
        }

        __global__ void face_score_kernel(const float* vertices, const int32_t* faces, const uint32_t face_count, const TsdfView view, const float* depth,
                                          const float* tolerances, float* score) {
            const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * kVerticesPerThread;
            if (first >= face_count)
                return;
            const RollingShutterParameters readout = readout_of(view);
            const float* m = view.viewmat;
            const glm::fvec3 center(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                                    -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
            with_model(view, [&](const auto& model) {
                for (uint32_t f = first; f < min(first + kVerticesPerThread, face_count); ++f) {
                    const auto vertex = [&](const int c) {
                        const int32_t v = faces[3 * static_cast<uint64_t>(f) + c];
                        return glm::fvec3(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2]);
                    };
                    const glm::fvec3 a = vertex(0), b = vertex(1), c = vertex(2);
                    const glm::fvec3 cross = glm::cross(b - a, c - a);
                    const glm::fvec3 middle = (a + b + c) / 3.f;
                    const glm::fvec3 to_camera = center - middle;
                    const float distance = glm::length(to_camera), area = glm::length(cross);
                    const float cosine = area > 0.f && distance > 0.f ? glm::dot(cross, to_camera) / (area * distance) : 0.f;
                    float result = 0.f;
                    if (cosine > 0.f) {
                        const glm::fvec3 points[7] = {a, b, c, .5f * (a + b), .5f * (b + c), .5f * (c + a), middle};
                        int seen = 0;
                        for (const auto& point : points) {
                            const Pixel pixel = project(model, view, readout, point);
                            if (!pixel.valid)
                                continue;
                            const float measured = depth[pixel.y * view.width + pixel.x];
                            seen += measured > 0.f && fabsf(measured - pixel.range) < tolerances[f];
                        }
                        if (2 * seen >= 7) {
                            const float share = static_cast<float>(seen) / 7.f;
                            const float d = fmaxf(distance, kColorMinDistance);
                            const float square = cosine * cosine;
                            result = share * share * square * square * square / (d * d);
                        }
                    }
                    score[f] = result;
                }
            });
        }

        __global__ void texture_kernel(const float* texels, const uint32_t count, const TsdfView view, const int32_t view_label, const int32_t* labels, const float* depth, const float* photo,
                                       const float* low_photo, const float* tolerances, const uint32_t* mask, const bool own_pixel, const bool cross_view_color,
                                       float* low_sum, float* low_weight, float* high, float* best_weight) {
            const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * kVerticesPerThread;
            if (first >= count)
                return;
            const uint32_t width = view.width, pixels = view.width * view.height;
            const RollingShutterParameters readout = readout_of(view);
            const float* m = view.viewmat;
            const glm::fvec3 center(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                                    -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
            with_model(view, [&](const auto& model) {
                for (uint32_t t = first; t < min(first + kVerticesPerThread, count); ++t) {
                    const glm::fvec3 point(texels[3 * t], texels[3 * t + 1], texels[3 * t + 2]);
                    const Pixel pixel = project(model, view, readout, point);
                    if (!pixel.valid)
                        continue;
                    const float sx = pixel.u - .5f, sy = pixel.v - .5f;
                    const float fx0 = floorf(sx), fy0 = floorf(sy);
                    if (fx0 < 0.f || fy0 < 0.f || fx0 + 1.f >= static_cast<float>(view.width) || fy0 + 1.f >= static_cast<float>(view.height))
                        continue;
                    const uint32_t at = static_cast<uint32_t>(fy0) * width + static_cast<uint32_t>(fx0);
                    // A texel next to an occluding edge has no clean color in this view. Only a depth in front of
                    // the surface hides it; one behind is the mesh and the splats disagreeing about the surface,
                    // which the photo still colors correctly. Refusing those used to blank almost half the texels,
                    // which then took a blend of the other views and lost the sharpness of lettering.
                    const bool chosen = labels[t] == view_label;
                    bool clean = true;
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t corner = at + uint32_t(k >> 1) * width + uint32_t(k & 1);
                        // A masked pixel has no depth either, but the photo there holds the object the mask took
                        // out, so it must not color the surface even for the view that owns the texel. The bits
                        // mark the pixels that are kept, as mesh_apply_mask reads them.
                        if (mask != nullptr && ((mask[corner >> 5] >> (corner & 31)) & 1u) == 0u) {
                            clean = false;
                            break;
                        }
                        const float measured = depth[corner];
                        if (!own_pixel) {
                            // The original sampler: every corner of the four must lie on the surface, in front or
                            // behind, which blanked most thin lettering.
                            clean = clean && measured > 0.f && fabsf(measured - pixel.range) < tolerances[t];
                            continue;
                        }
                        // A hole in the splats is not an occluder. The face-level score already vouched that the
                        // view that owns this texel sees the face, and demanding a depth at every corner of it
                        // blanked most thin lettering, which the blend then washed out. The other views have no
                        // such voucher and keep the strict test, so their detail is not taken from a hole.
                        if (chosen) {
                            // The face's own view was vouched for by the face-level score, seven points of which had
                            // to lie on the surface. A 5 mm texel is finer than the depth map can resolve, so letting
                            // the four corners veto it turned most of the lettering into the blurred blend of the
                            // other views. The patch path copies these pixels without asking the depth at all.
                            continue;
                        }
                        if (measured <= 0.f) {
                            clean = false;
                            continue;
                        }
                        clean = clean && measured >= pixel.range - tolerances[t] &&
                                measured <= pixel.range + kBehindTolerance * tolerances[t];
                    }
                    if (!clean)
                        continue;
                    const float w = 1.f / fmaxf(glm::length(center - point), kColorMinDistance);
                    // The view chosen for the face owns this texel: take its pixel whole. A texel here is usually
                    // finer than one photo pixel, and bilinear then blends the four pixels around it, which is exactly
                    // what washes lettering out; the patch path copies the pixel and stays sharp.
                    float color[3], low[3];
                    if (own_pixel && chosen) {
                        const uint32_t nx = min(static_cast<uint32_t>(max(sx + .5f, 0.f)), width - 1);
                        const uint32_t ny = min(static_cast<uint32_t>(max(sy + .5f, 0.f)), view.height - 1);
                        const uint64_t nearest = static_cast<uint64_t>(ny) * width + nx;
                        for (uint32_t c = 0; c < 3; ++c)
                            color[c] = photo[c * static_cast<uint64_t>(pixels) + nearest];
                    } else {
                        sample_bilinear(photo, pixels, at, width, sx - fx0, sy - fy0, color);
                    }
                    sample_bilinear(low_photo, pixels, at, width, sx - fx0, sy - fy0, low);
                    for (uint32_t c = 0; c < 3; ++c)
                        low_sum[3 * static_cast<uint64_t>(t) + c] += w * low[c];
                    low_weight[t] += w;
                    // The chosen view keeps its whole color, and another view only its detail, over the levels of all.
                    // Composing across views keeps only its detail as well, so that its low frequencies, where photos
                    // disagree, come from the mean of all rather than from one face's photo.
                    const float rank = chosen ? INFINITY : w;
                    if (rank > best_weight[t]) {
                        best_weight[t] = rank;
                        for (uint32_t c = 0; c < 3; ++c)
                            high[3 * static_cast<uint64_t>(t) + c] = chosen && !cross_view_color ? color[c] : color[c] - low[c];
                    }
                }
            });
        }

        [[nodiscard]] uint32_t launch_blocks(const uint64_t count) {
            return static_cast<uint32_t>((count + kThreads - 1) / kThreads);
        }
    } // namespace

    void tsdf_touch_keys_range(const float* depth, const float* rays, const TsdfView& view, const TsdfGrid& grid,
                               const uint32_t reach, const uint64_t first_sample, const uint64_t sample_count,
                               uint64_t* keys, cudaStream_t stream) {
        if (sample_count == 0)
            return;
        touch_kernel<<<launch_blocks(sample_count), kThreads, 0, stream>>>(depth, rays, view, grid, reach, first_sample,
                                                                          sample_count, keys);
        LFS_CUDA_LAUNCH_CHECK(stream, "tsdf.touch");
    }

    void tsdf_touch_keys(const float* depth, const float* rays, const TsdfView& view, const TsdfGrid& grid, const uint32_t reach,
                         uint64_t* keys, cudaStream_t stream) {
        const uint64_t samples = static_cast<uint64_t>((view.width + 1) / 2) * ((view.height + 1) / 2);
        tsdf_touch_keys_range(depth, rays, view, grid, reach, 0, samples, keys, stream);
    }

    size_t tsdf_sort_unique_workspace_bytes(const size_t count, cudaStream_t stream) {
        if (count == 0)
            return 0;
        uint64_t* keys = nullptr;
        uint64_t* scratch = nullptr;
        uint64_t* counter = nullptr;
        size_t sort_bytes = 0, unique_bytes = 0;
        LFS_CUDA_CHECK_MSG(cub::DeviceRadixSort::SortKeys(nullptr, sort_bytes, keys, scratch, count, 0, 64, stream),
                           "tsdf.sort_keys workspace query");
        LFS_CUDA_CHECK_MSG(cub::DeviceSelect::Unique(nullptr, unique_bytes, scratch, keys, counter,
                                                     static_cast<int64_t>(count), stream),
                           "tsdf.unique_keys workspace query");
        return sort_bytes > unique_bytes ? sort_bytes : unique_bytes;
    }

    size_t tsdf_sort_unique(uint64_t* keys, uint64_t* scratch, const size_t count, uint64_t* counter, cudaStream_t stream) {
        if (count == 0)
            return 0;
        lfs::core::tensor_ops::run_cub_operation("tsdf.sort_keys", stream, [&](void* workspace, size_t& bytes) {
            return cub::DeviceRadixSort::SortKeys(workspace, bytes, keys, scratch, count, 0, 64, stream);
        });
        lfs::core::tensor_ops::run_cub_operation("tsdf.unique_keys", stream, [&](void* workspace, size_t& bytes) {
            return cub::DeviceSelect::Unique(workspace, bytes, scratch, keys, counter, static_cast<int64_t>(count), stream);
        });
        uint64_t unique = 0;
        LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&unique, counter, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream), "tsdf.unique count");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "tsdf.unique sync");
        uint64_t last = 0;
        if (unique > 0) {
            LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&last, keys + unique - 1, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream), "tsdf.unique last");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "tsdf.unique last sync");
        }
        return unique > 0 && last == kTsdfNoKey ? unique - 1 : unique;
    }

    void tsdf_tile_bounds(const float* depth, const uint32_t width, const uint32_t height,
                          float* raw_low, float* raw_high, float* low, float* high, cudaStream_t stream) {
        const uint32_t tiles_x = tsdf_tile_count(width), tiles_y = tsdf_tile_count(height);
        raw_bounds_kernel<<<launch_blocks(uint64_t{tiles_x} * tiles_y), kThreads, 0, stream>>>(depth, width, height, raw_low, raw_high);
        LFS_CUDA_LAUNCH_CHECK(stream, "tsdf.raw_bounds");
        dilate_bounds_kernel<<<launch_blocks(uint64_t{tiles_x} * tiles_y), kThreads, 0, stream>>>(raw_low, raw_high, tiles_x, tiles_y, low, high);
        LFS_CUDA_LAUNCH_CHECK(stream, "tsdf.dilate_bounds");
    }

    uint32_t tsdf_classify_blocks(const uint64_t* block_keys, const uint32_t block_count, const TsdfView& view, const TsdfGrid& grid,
                                  const float* low, const float* high, float* carve, uint32_t* near_blocks, uint32_t* near_count,
                                  cudaStream_t stream) {
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(near_count, 0, sizeof(uint32_t), stream), "tsdf.classify clear");
        classify_kernel<<<launch_blocks(block_count), kThreads, 0, stream>>>(block_keys, block_count, view, grid, low, high, carve, near_blocks, near_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "tsdf.classify");
        uint32_t count = 0;
        LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&count, near_count, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream), "tsdf.classify count");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "tsdf.classify sync");
        return count;
    }

    void tsdf_integrate(const uint64_t* block_keys, const uint32_t* near_blocks, const uint32_t near_count,
                        const TsdfView& view, const TsdfGrid& grid, const float* depth,
                        float* sum, float* weight, uint16_t* views, cudaStream_t stream) {
        if (near_count == 0)
            return;
        integrate_kernel<<<launch_blocks(near_count), kThreads, 0, stream>>>(block_keys, near_blocks, near_count, view, grid, depth, sum, weight, views);
        LFS_CUDA_LAUNCH_CHECK(stream, "tsdf.integrate");
    }

    uint64_t tsdf_collect_voxels(const uint64_t* block_keys, const uint32_t block_count, const uint32_t first_block,
                                 const uint32_t last_block, const TsdfGrid& grid,
                                 const float* sum, const float* weight, const uint16_t* views, const float* carve,
                                 const uint32_t min_views, uint64_t* keys, float* tsdf, uint64_t* counter, cudaStream_t stream,
                                 uint64_t* reasons) {
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(counter, 0, sizeof(uint64_t), stream), "tsdf.collect clear");
        if (reasons != nullptr)
            LFS_CUDA_CHECK_MSG(cudaMemsetAsync(reasons, 0, kTallySlots * sizeof(uint64_t), stream), "tsdf.collect reasons clear");
        collect_kernel<<<launch_blocks(last_block - first_block), kThreads, 0, stream>>>(block_keys, block_count, first_block, last_block, grid, sum, weight, views, carve,
                                                                                         min_views, keys, tsdf, counter, reasons);
        LFS_CUDA_LAUNCH_CHECK(stream, "tsdf.collect");
        uint64_t count = 0;
        LFS_CUDA_CHECK_MSG(cudaMemcpyAsync(&count, counter, sizeof(uint64_t), cudaMemcpyDeviceToHost, stream), "tsdf.collect count");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "tsdf.collect sync");
        return count;
    }

    void mesh_color_accumulate(const float* vertices, const uint32_t vertex_count, const TsdfView& view, const float* depth, const float* photo,
                               const float tolerance, float* color_sum, float* color_weight, cudaStream_t stream) {
        const uint64_t threads = (static_cast<uint64_t>(vertex_count) + kVerticesPerThread - 1) / kVerticesPerThread;
        color_kernel<<<launch_blocks(threads), kThreads, 0, stream>>>(vertices, vertex_count, view, depth, photo, tolerance, color_sum, color_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.color");
    }

    namespace {
        __global__ void pack_mask_kernel(const float* mask, const uint32_t pixels, uint32_t* bits) {
            const uint32_t word = blockIdx.x * blockDim.x + threadIdx.x;
            if (uint64_t{word} * 32 >= pixels)
                return;
            uint32_t value = 0;
            for (uint32_t b = 0; b < 32; ++b) {
                const uint64_t p = uint64_t{word} * 32 + b;
                if (p < pixels && mask[p] != 0.f)
                    value |= 1u << b;
            }
            bits[word] = value;
        }

        __global__ void apply_mask_kernel(float* depth, const uint32_t pixels, const uint32_t* bits) {
            const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= pixels)
                return;
            depth[p] *= (bits[p >> 5] >> (p & 31)) & 1u ? 1.f : 0.f;
        }
    } // namespace

    void mesh_pack_mask(const float* mask, const uint32_t pixels, uint32_t* bits, cudaStream_t stream) {
        const uint64_t words = (uint64_t{pixels} + 31) / 32;
        pack_mask_kernel<<<launch_blocks(words), kThreads, 0, stream>>>(mask, pixels, bits);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.pack_mask");
    }

    void mesh_apply_mask(float* depth, const uint32_t pixels, const uint32_t* bits, cudaStream_t stream) {
        apply_mask_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(depth, pixels, bits);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.apply_mask");
    }

    void mesh_photo_low_pass(const float* photo, const float* depth, const uint32_t width, const uint32_t height, const int radius,
                             float* scratch, float* weights, float* low, cudaStream_t stream) {
        const uint64_t pixels = uint64_t{width} * height;
        valid_pixels_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(depth, static_cast<uint32_t>(pixels), weights);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.valid_pixels");
        blur_pass_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(photo, weights, width, height, radius, true, scratch, weights + pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.blur_x");
        blur_pass_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(scratch, weights + pixels, width, height, radius, false, low, weights);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.blur_y");
    }

    void mesh_face_view_score(const float* vertices, const int32_t* faces, const uint32_t face_count, const TsdfView& view, const float* depth,
                              const float* tolerances, float* score, cudaStream_t stream) {
        const uint64_t threads = (static_cast<uint64_t>(face_count) + kVerticesPerThread - 1) / kVerticesPerThread;
        face_score_kernel<<<launch_blocks(threads), kThreads, 0, stream>>>(vertices, faces, face_count, view, depth, tolerances, score);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.face_score");
    }

    void mesh_texture_accumulate(const float* texels, const uint32_t count, const TsdfView& view, const int32_t view_label, const int32_t* labels, const float* depth, const float* photo,
                                 const float* low_photo, const float* tolerances, const uint32_t* mask, const bool own_pixel, const bool cross_view_color, float* low_sum,
                                 float* low_weight, float* high, float* best_weight, cudaStream_t stream) {
        const uint64_t threads = (static_cast<uint64_t>(count) + kVerticesPerThread - 1) / kVerticesPerThread;
        texture_kernel<<<launch_blocks(threads), kThreads, 0, stream>>>(texels, count, view, view_label, labels, depth, photo, low_photo, tolerances, mask, own_pixel, cross_view_color, low_sum, low_weight, high, best_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.texture");
    }

} // namespace gsplat_lfs
