/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cuda_runtime.h>

namespace lfs::training {

    // The per-view blend weight has already been divided by the image area.
    // This term adds a gradient directly to the unactivated opacity.
    __device__ __forceinline__ float visible_opacity_entropy_gradient(
        const float weight, const float blend_weight, const float opacity, const float mip_compensation) {
        const float effective_opacity = mip_compensation * opacity;
        const float visible_area = fminf(blend_weight / fmaxf(effective_opacity, 1.0f / 255.0f), 1.0f);
        const float transparency = fmaxf(1.0f - effective_opacity, 0.0f);
        const float area_boost = 1.0f + 6000.0f * visible_area * transparency;
        return weight * visible_area * area_boost * blend_weight * (transparency * transparency) * (1.0f - opacity);
    }

} // namespace lfs::training
