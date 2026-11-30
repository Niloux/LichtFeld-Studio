/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "rasterization/gsplat/TsdfFusion.h"
#include <cuda_runtime.h>

namespace lfs::training {

    // The adaptive sampler's knobs, named as the reference extractor names them: the band is a few
    // pixel footprints wide, clean and deep_weight shape how strongly one camera carves on its own.
    struct AdaptiveSampleParams {
        float band_pixels = 6.f;
        float clean = .2f;
        float deep_weight = .01f;
        float iso = .5f;
        float max_range = 0.f;
        float weight_range = 0.f; // reserved; the moments fusion does not use it
    };

    // Folds one view's occupancy vote into the per-vertex sums, following the reference opacity field:
    // each pixel carries a rendered occupancy line (coverage m0 and the c0, c1 of the profile), which
    // gives the occupancy at any point. The four pixel corners are blended by their occupancy, not
    // their moments, so a surface edge is not smeared across. Per vertex:
    //   carve   = max(carve, nu * max(1 - occ_max/clean, 0))   a sharp camera seeing empty space
    //   weight += nu * (1 + (deep_weight - 1) * deep)          how much this camera's vote counts
    //   vote   += weight * occ                                 its occupancy verdict
    //   solid   = max(solid, nu * (1 - deep))                  a sharp camera seeing matter
    //   closest  = max(closest, 1 - behind / band)            how near this camera's surface is, in bands
    // deep grows from 0 at the surface band to 1 when the point is a band behind it, so a camera that
    // sees far past a point barely solidifies it. view_count is kept for the log only.
    //
    // The same view also records how close its surface is, in bands: closest = max over views of
    // 1 - behind / band, which is 1 at the surface and 0 one band behind it. That is the robust test for
    // occluded interior, because unlike a vote it does not depend on how much of the pixel the surface
    // covers, so a thin pole seen by a few pixels still counts as a surface.
    void adaptive_sample_view(const float* verts, int count, const gsplat_lfs::TsdfView& view,
                              const AdaptiveSampleParams& params, const float* m0, const float* c0,
                              const float* c1, float* carve, float* weight, float* vote, float* solid,
                              float* closest, int* view_count, cudaStream_t stream);

    // The view-independent half of the field: the Gaussians' own density, which no camera can vote
    // away. Its arrays are indexed by leaf, in the order the leaves were sorted (Morton order).
    struct AdaptiveStaticScene {
        const float* mean = nullptr;     // [3 * leaves]
        const float* axes = nullptr;     // [9 * leaves] the three principal axes, three floats each
        const float* invs2 = nullptr;    // [3 * leaves] 1 / sigma^2 per axis
        const float* k2 = nullptr;       // [leaves] squared Mahalanobis cutoff
        const float* opac = nullptr;     // [leaves] opacity, damped for flat Gaussians
        const float* leaf_min = nullptr; // [3 * leaves]
        const float* leaf_max = nullptr; // [3 * leaves]
        const int* internal = nullptr;   // [2 * nodes] left, right; a negative child is ~leaf
        const float* node_min = nullptr; // [3 * nodes]
        const float* node_max = nullptr; // [3 * nodes]
        int leaves = 0;
        int nodes = 0;
        float alpha_threshold = 1.f / 255.f;
    };

    // occ = 1 - exp(sum over the Gaussians containing the point of log(1 - density)). A surface the
    // Gaussians agree on stays occupied whatever one camera under-reads, and the ground's density does
    // not depend on the angle it was seen from.
    void adaptive_occ_static(const AdaptiveStaticScene& scene, const float* xyz, int count, float* occ,
                             cudaStream_t stream);

} // namespace lfs::training
