/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "SphericalBeta.h"
#include "Common.h"
#include "Utils.cuh"

#include <cmath>
#include <stdexcept>

namespace gsplat_lfs {

    namespace {
        constexpr uint32_t kSbThreads = 256u;

        __device__ __forceinline__ float sb_softplus(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return x;
            }
            return log1pf(expf(z)) / kSbSoftplusBeta;
        }

        __device__ __forceinline__ float sb_softplus_deriv(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return 1.0f;
            }
            if (z < -20.0f) {
                return expf(z);
            }
            return 1.0f / (1.0f + expf(-z));
        }

        __global__ void __launch_bounds__(kSbThreads) spherical_beta_add_fwd_kernel(
            const float* __restrict__ dirs,
            const float* __restrict__ sb_params,
            const int32_t* __restrict__ radii,
            const uint32_t sb_lobes,
            const uint32_t C,
            const uint32_t N,
            const uint32_t color_stride,
            float* __restrict__ colors,
            const int32_t* __restrict__ vis_gids) {
            const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
            if (idx >= C * N) {
                return;
            }
            if (radii != nullptr && (radii[2u * idx] <= 0 || radii[2u * idx + 1u] <= 0)) {
                return;
            }
            const uint32_t p = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[idx]) : (idx % N);
            const float dx = dirs[idx * 3u + 0u];
            const float dy = dirs[idx * 3u + 1u];
            const float dz = dirs[idx * 3u + 2u];
            const float dir_sq = dx * dx + dy * dy + dz * dz;
            if (dir_sq <= 1e-12f) {
                return;
            }
            const float inv_len = rsqrtf(dir_sq);
            const float vx = dx * inv_len;
            const float vy = dy * inv_len;
            const float vz = dz * inv_len;

            const float* const row = sb_params + static_cast<size_t>(p) * sb_lobes * kSbParamsPerLobe;
            float add_r = 0.0f;
            float add_g = 0.0f;
            float add_b = 0.0f;

            for (uint32_t l = 0; l < sb_lobes; ++l) {
                const float* const lobe = row + l * kSbParamsPerLobe;
                const float theta = lobe[3];
                const float phi = lobe[4];
                float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
                sincosf(theta, &sin_t, &cos_t);
                sincosf(phi, &sin_p, &cos_p);

                const float ax = sin_t * cos_p;
                const float ay = sin_t * sin_p;
                const float az = cos_t;
                const float cos_sim = vx * ax + vy * ay + vz * az;
                if (cos_sim <= 1e-7f) {
                    continue;
                }

                const float beta_clamped = fminf(fmaxf(lobe[5], -4.0f), 4.0f);
                const float exponent = 4.0f * expf(beta_clamped);
                const float w = powf(cos_sim, exponent);

                add_r += sb_softplus(lobe[0]) * w;
                add_g += sb_softplus(lobe[1]) * w;
                add_b += sb_softplus(lobe[2]) * w;
            }

            float* const out = colors + static_cast<size_t>(idx) * color_stride;
            out[0] += add_r;
            out[1] += add_g;
            out[2] += add_b;
        }

        __global__ void __launch_bounds__(kSbThreads) spherical_beta_bwd_kernel(
            const float* __restrict__ dirs,
            const float* __restrict__ sb_params,
            const float* __restrict__ v_colors,
            const uint32_t sb_lobes,
            const uint32_t C,
            const uint32_t N,
            const uint32_t color_stride,
            float* __restrict__ v_sb_params,
            float* __restrict__ v_means,
            const int32_t* __restrict__ vis_gids) {
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= N) {
                return;
            }
            const uint32_t p = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[vid]) : vid;

            const size_t lobe_stride = static_cast<size_t>(sb_lobes) * kSbParamsPerLobe;
            const float* const row = sb_params + static_cast<size_t>(p) * lobe_stride;
            float* const grad_row = v_sb_params + static_cast<size_t>(p) * lobe_stride;

            float g_sb[kSbMaxLobes * kSbParamsPerLobe];
#pragma unroll
            for (int k = 0; k < kSbMaxLobes * kSbParamsPerLobe; ++k) {
                g_sb[k] = 0.0f;
            }
            float g_mean_x = 0.0f;
            float g_mean_y = 0.0f;
            float g_mean_z = 0.0f;
            bool any = false;

            for (uint32_t cam = 0; cam < C; ++cam) {
                const uint32_t idx = cam * N + vid;
                const float* const vc = v_colors + static_cast<size_t>(idx) * color_stride;
                const float vr = vc[0];
                const float vg = vc[1];
                const float vb = vc[2];
                if (vr == 0.0f && vg == 0.0f && vb == 0.0f) {
                    continue;
                }

                const float dx = dirs[idx * 3u + 0u];
                const float dy = dirs[idx * 3u + 1u];
                const float dz = dirs[idx * 3u + 2u];
                const float dir_sq = dx * dx + dy * dy + dz * dz;
                if (dir_sq <= 1e-12f) {
                    continue;
                }
                const float inv_len = rsqrtf(dir_sq);
                const float vx = dx * inv_len;
                const float vy = dy * inv_len;
                const float vz = dz * inv_len;

                any = true;
                float g_vx = 0.0f;
                float g_vy = 0.0f;
                float g_vz = 0.0f;

                for (uint32_t l = 0; l < sb_lobes; ++l) {
                    const uint32_t off = l * kSbParamsPerLobe;
                    const float r_raw = row[off + 0];
                    const float g_raw = row[off + 1];
                    const float b_raw = row[off + 2];
                    const float theta = row[off + 3];
                    const float phi = row[off + 4];
                    const float beta_raw = row[off + 5];

                    float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
                    sincosf(theta, &sin_t, &cos_t);
                    sincosf(phi, &sin_p, &cos_p);

                    const float ax = sin_t * cos_p;
                    const float ay = sin_t * sin_p;
                    const float az = cos_t;
                    const float cos_sim = vx * ax + vy * ay + vz * az;
                    if (cos_sim <= 1e-7f) {
                        continue;
                    }

                    const float beta_clamped = fminf(fmaxf(beta_raw, -4.0f), 4.0f);
                    const float exponent = 4.0f * expf(beta_clamped);
                    const float w = powf(cos_sim, exponent);

                    const float ar = sb_softplus(r_raw);
                    const float ag = sb_softplus(g_raw);
                    const float ab = sb_softplus(b_raw);

                    g_sb[off + 0] += vr * w * sb_softplus_deriv(r_raw);
                    g_sb[off + 1] += vg * w * sb_softplus_deriv(g_raw);
                    g_sb[off + 2] += vb * w * sb_softplus_deriv(b_raw);

                    const float dot_c = vr * ar + vg * ag + vb * ab;
                    const float d_safe = (exponent < 1.0f) ? fmaxf(cos_sim, 1e-3f) : cos_sim;
                    const float v_cos = dot_c * exponent * powf(d_safe, exponent - 1.0f);

                    if (beta_raw >= -4.0f && beta_raw <= 4.0f) {
                        g_sb[off + 5] += dot_c * w * exponent * logf(fmaxf(cos_sim, 1e-7f));
                    }

                    // d(axis)/d(theta) = (cos_t*cos_p, cos_t*sin_p, -sin_t)
                    const float d_theta = vx * (cos_t * cos_p) + vy * (cos_t * sin_p) - vz * sin_t;
                    // d(axis)/d(phi) = (-sin_t*sin_p, sin_t*cos_p, 0)
                    const float d_phi = vx * (-sin_t * sin_p) + vy * (sin_t * cos_p);

                    g_sb[off + 3] += v_cos * d_theta;
                    g_sb[off + 4] += v_cos * d_phi;

                    g_vx += v_cos * ax;
                    g_vy += v_cos * ay;
                    g_vz += v_cos * az;
                }

                if (v_means != nullptr) {
                    const float dot_vv = g_vx * vx + g_vy * vy + g_vz * vz;
                    g_mean_x += (g_vx - dot_vv * vx) * inv_len;
                    g_mean_y += (g_vy - dot_vv * vy) * inv_len;
                    g_mean_z += (g_vz - dot_vv * vz) * inv_len;
                }
            }

            if (!any) {
                return;
            }

            for (uint32_t k = 0; k < sb_lobes * kSbParamsPerLobe; ++k) {
                grad_row[k] += g_sb[k];
            }
            if (v_means != nullptr) {
                v_means[p * 3u + 0u] += g_mean_x;
                v_means[p * 3u + 1u] += g_mean_y;
                v_means[p * 3u + 2u] += g_mean_z;
            }
        }
    } // namespace

    void launch_spherical_beta_add_fwd_kernel(
        const float* dirs,
        const float* sb_params,
        const int32_t* radii,
        const uint32_t sb_lobes,
        const uint32_t C,
        const uint32_t N,
        const uint32_t color_stride,
        float* colors,
        cudaStream_t stream,
        const int32_t* vis_gids) {
        if (sb_lobes == 0 || sb_params == nullptr || dirs == nullptr || colors == nullptr || C == 0 || N == 0) {
            return;
        }
        if (sb_lobes > kSbMaxLobes) {
            throw std::invalid_argument("launch_spherical_beta_add_fwd_kernel: sb_lobes exceeds maximum");
        }
        const uint64_t total = static_cast<uint64_t>(C) * N;
        const uint32_t blocks = static_cast<uint32_t>((total + kSbThreads - 1u) / kSbThreads);
        spherical_beta_add_fwd_kernel<<<blocks, kSbThreads, 0, stream>>>(
            dirs, sb_params, radii, sb_lobes, C, N, color_stride, colors, vis_gids);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sb_add_fwd");
    }

    void launch_spherical_beta_bwd_kernel(
        const float* dirs,
        const float* sb_params,
        const float* v_colors,
        const uint32_t sb_lobes,
        const uint32_t C,
        const uint32_t N,
        const uint32_t color_stride,
        float* v_sb_params,
        float* v_means,
        cudaStream_t stream,
        const int32_t* vis_gids) {
        if (sb_lobes == 0 || sb_params == nullptr || dirs == nullptr || v_colors == nullptr ||
            v_sb_params == nullptr || C == 0 || N == 0) {
            return;
        }
        if (sb_lobes > kSbMaxLobes) {
            throw std::invalid_argument("launch_spherical_beta_bwd_kernel: sb_lobes exceeds maximum");
        }
        const uint32_t blocks = (N + kSbThreads - 1u) / kSbThreads;
        spherical_beta_bwd_kernel<<<blocks, kSbThreads, 0, stream>>>(
            dirs, sb_params, v_colors, sb_lobes, C, N, color_stride, v_sb_params, v_means, vis_gids);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sb_bwd");
    }

} // namespace gsplat_lfs
