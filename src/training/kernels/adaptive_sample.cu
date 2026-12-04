/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/adaptive_sample.hpp"
#include "training/rasterization/gsplat/ViewProject.h"

namespace lfs::training {

    namespace {
        // One pixel's occupancy at depth z, and how far behind its surface the point is. The pixel
        // carries the reference's occupancy line directly: coverage m0 and the profile c0 + c1 * z.
        // False when the pixel saw nothing (m0 = 0), so it abstains rather than voting.
        __device__ __forceinline__ bool corner_vote(const float m0, const float c0, const float c1, const float z,
                                                    const float iso, float& occ, float& behind) {
            if (!(m0 > 0.f))
                return false;
            const float e = fmaxf(c0 + c1 * z, 0.f);
            occ = fminf(m0, 1.f - __expf(-e * e));
            // a ray that never reaches the level has its surface at infinity
            const float level = sqrtf(-__logf(1.f - iso));
            behind = -z;
            if (m0 >= iso && c1 > 0.f)
                behind = fminf(fmaxf((c0 + c1 * z - level) / c1, -z), z);
            return true;
        }
    } // namespace

    __global__ void adaptive_sample_view_kernel(const float* __restrict__ verts, const int count,
                                                const gsplat_lfs::TsdfView view, const AdaptiveSampleParams params,
                                                const float* __restrict__ m0, const float* __restrict__ c0,
                                                const float* __restrict__ c1, float* __restrict__ carve,
                                                float* __restrict__ weight, float* __restrict__ vote,
                                                float* __restrict__ solid, float* __restrict__ closest,
                                                int* __restrict__ view_count) {
        const int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i >= count)
            return;
        // The projection the depth render used: the view's own model and distortion, and its rolling
        // shutter readout, so a sample lands on the pixel whose moments it is compared with.
        const glm::fvec3 world(verts[3 * i], verts[3 * i + 1], verts[3 * i + 2]);
        const RollingShutterParameters readout = gsplat_lfs::readout_of(view);
        gsplat_lfs::Pixel pixel;
        gsplat_lfs::with_model(view, [&](const auto& model) {
            pixel = gsplat_lfs::project(model, view, readout, world);
        });
        if (!pixel.valid)
            return;
        const float z = pixel.range;
        if (params.max_range > 0.f && z > params.max_range)
            return;
        // The four pixel corners around the continuous image point, blended by occupancy: a blend of
        // moments would invent a surface across an edge, a blend of occupancies does not.
        float sx = pixel.u - 0.5f, sy = pixel.v - 0.5f;
        int j0 = int(floorf(sx)), i0 = int(floorf(sy));
        const float fx = sx - float(j0), fy = sy - float(i0);
        int j1 = j0 + 1, i1 = i0 + 1;
        const int w = int(view.width), h = int(view.height);
        j0 = min(max(j0, 0), w - 1);
        j1 = min(max(j1, 0), w - 1);
        i0 = min(max(i0, 0), h - 1);
        i1 = min(max(i1, 0), h - 1);
        const int idx[4] = {i0 * w + j0, i0 * w + j1, i1 * w + j0, i1 * w + j1};
        const float cw[4] = {(1.f - fx) * (1.f - fy), fx * (1.f - fy), (1.f - fx) * fy, fx * fy};
        float acc = 0.f, bacc = 0.f, wsum = 0.f, occ_max = 0.f;
        for (int t = 0; t < 4; ++t) {
            if (!(cw[t] > 0.f))
                continue;
            float occ, behind;
            if (!corner_vote(m0[idx[t]], c0[idx[t]], c1[idx[t]], z, params.iso, occ, behind))
                continue;
            acc += cw[t] * occ;
            bacc += cw[t] * behind;
            wsum += cw[t];
            occ_max = fmaxf(occ_max, occ);
        }
        if (wsum <= 0.f)
            return; // abstain: no corner of this pixel saw a surface
        const float occ = fminf(fmaxf(acc / wsum, 0.f), 1.f);
        const float behind = bacc / wsum;
        // nu: pixels per world unit at the point, so the band follows the camera's own resolution.
        const float nu = sqrtf(fmaxf(view.fx * view.fy, 1e-12f)) / fmaxf(z, 1e-9f);
        const float band = params.band_pixels / nu;
        const float deep = fminf(fmaxf(behind / band - 1.f, 0.f), 1.f);
        const float wgt = nu * (1.f + (params.deep_weight - 1.f) * deep);
        carve[i] = fmaxf(carve[i], nu * fmaxf(1.f - occ_max / params.clean, 0.f));
        weight[i] += wgt;
        vote[i] += wgt * occ;
        if (occ >= params.iso)
            solid[i] = fmaxf(solid[i], nu * (1.f - deep));
        // How close the nearest camera's surface is, in bands: 1 at the surface, 0 one band behind it,
        // negative past that. The maximum over the views is what tells a surface from occluded interior:
        // a surface a camera actually sees is close in at least one view, while interior behind an
        // occluder is far in all of them. Unlike a vote gated by occupancy this does not depend on how
        // much of the pixel the surface covers, so a thin pole is not mistaken for interior.
        closest[i] = fmaxf(closest[i], fminf(1.f - behind / band, 1.f));
        view_count[i] += 1;
    }

    void adaptive_sample_view(const float* verts, const int count, const gsplat_lfs::TsdfView& view,
                              const AdaptiveSampleParams& params, const float* m0, const float* c0,
                              const float* c1, float* carve, float* weight, float* vote, float* solid,
                              float* closest, int* view_count, cudaStream_t stream) {
        if (count <= 0)
            return;
        constexpr int kThreads = 256;
        const int blocks = (count + kThreads - 1) / kThreads;
        adaptive_sample_view_kernel<<<blocks, kThreads, 0, stream>>>(verts, count, view, params, m0, c0, c1,
                                                                    carve, weight, vote, solid, closest,
                                                                    view_count);
    }

    namespace {
        // One Gaussian's density at a point: its opacity, cut off outside the ellipsoid where it has
        // faded below the threshold visibility. Leaves are the same orthonormal axes the sampler uses.
        __device__ __forceinline__ float static_density(const AdaptiveStaticScene& s, const int leaf,
                                                        const float3 p) {
            const float* m = s.mean + 3 * size_t(leaf);
            const float dx = p.x - m[0], dy = p.y - m[1], dz = p.z - m[2];
            const float* a = s.axes + 9 * size_t(leaf);
            const float u0 = dx * a[0] + dy * a[1] + dz * a[2];
            const float u1 = dx * a[3] + dy * a[4] + dz * a[5];
            const float u2 = dx * a[6] + dy * a[7] + dz * a[8];
            const float* is = s.invs2 + 3 * size_t(leaf);
            const float q = u0 * u0 * is[0] + u1 * u1 * is[1] + u2 * u2 * is[2];
            if (q >= s.k2[leaf])
                return 0.f;
            return s.opac[leaf] * __expf(-0.5f * q);
        }

        __device__ __forceinline__ bool box_contains(const float* lo, const float* hi, const float3 p) {
            return p.x >= lo[0] && p.x <= hi[0] && p.y >= lo[1] && p.y <= hi[1] && p.z >= lo[2] && p.z <= hi[2];
        }

        constexpr int kStaticStack = 64;

        __global__ void adaptive_occ_static_kernel(const AdaptiveStaticScene s, const float* __restrict__ xyz,
                                                   const int count, float* __restrict__ occ) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float3 p = make_float3(xyz[3 * size_t(i)], xyz[3 * size_t(i) + 1], xyz[3 * size_t(i) + 2]);
            if (s.leaves <= 0) {
                occ[i] = 0.f;
                return;
            }
            if (s.leaves == 1) {
                const float d = static_density(s, 0, p);
                occ[i] = d > s.alpha_threshold ? d : 0.f;
                return;
            }
            if (!box_contains(s.node_min, s.node_max, p)) {
                occ[i] = 0.f;
                return;
            }
            // Each Gaussian is one leaf, so it is visited at most once per query: densities combine
            // as transmittances instead of double counting where the supports overlap.
            float sum = 0.f;
            int stack[kStaticStack];
            int sp = 0;
            stack[sp++] = 0;
            while (sp > 0) {
                const int node = stack[--sp];
                const int children[2] = {s.internal[2 * size_t(node)], s.internal[2 * size_t(node) + 1]};
                for (int c = 0; c < 2; ++c) {
                    const int child = children[c];
                    if (child < 0) {
                        const int leaf = ~child;
                        if (!box_contains(s.leaf_min + 3 * size_t(leaf), s.leaf_max + 3 * size_t(leaf), p))
                            continue;
                        const float d = static_density(s, leaf, p);
                        if (d > s.alpha_threshold)
                            sum += __logf(1.f - fminf(d, .999f));
                    } else if (box_contains(s.node_min + 3 * size_t(child), s.node_max + 3 * size_t(child), p)) {
                        if (sp < kStaticStack)
                            stack[sp++] = child;
                    }
                }
            }
            occ[i] = 1.f - __expf(sum);
        }
    } // namespace

    void adaptive_occ_static(const AdaptiveStaticScene& scene, const float* xyz, const int count, float* occ,
                             cudaStream_t stream) {
        if (count <= 0)
            return;
        constexpr int kThreads = 128;
        const int blocks = (count + kThreads - 1) / kThreads;
        adaptive_occ_static_kernel<<<blocks, kThreads, 0, stream>>>(scene, xyz, count, occ);
    }


} // namespace lfs::training
