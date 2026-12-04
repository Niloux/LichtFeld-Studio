/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

// How a world point lands on a view's pixels, shared by everything that has to agree with the depth
// render: the TSDF fusion and the adaptive sampler. Kept out of TsdfFusion.cu so the sampler projects
// with the same camera model, distortion and rolling shutter as the render it compares against.

#include "Cameras.cuh"
#include "TsdfFusion.h"
#include <cstdint>

namespace gsplat_lfs {
    constexpr float kProjectMinRange = 0.05f;
    // Rolling shutter iterates from the poses of the frame's two ends; a point just outside
    // the frame at either end can still land inside it.
    constexpr float kProjectReadoutMargin = 0.1f;

    // Calls body once with this view's camera model.
    template <class Body>
    __device__ __forceinline__ void with_model(const TsdfView& v, Body&& body) {
        if (v.model == CameraModelType::FISHEYE) {
            OpenCVFisheyeCameraModel<>::Parameters p = {};
            p.resolution = {v.width, v.height};
            p.shutter_type = v.shutter;
            p.principal_point = {v.cx, v.cy};
            p.focal_length = {v.fx, v.fy};
            p.radial_coeffs = {v.radial[0], v.radial[1], v.radial[2], v.radial[3]};
            const OpenCVFisheyeCameraModel<> model(p);
            body(model);
        } else if (v.model == CameraModelType::THIN_PRISM_FISHEYE) {
            ThinPrismFisheyeCameraModel<>::Parameters p = {};
            p.resolution = {v.width, v.height};
            p.shutter_type = v.shutter;
            p.principal_point = {v.cx, v.cy};
            p.focal_length = {v.fx, v.fy};
            p.radial_coeffs = {v.radial[0], v.radial[1], v.radial[2], v.radial[3]};
            p.thin_prism_coeffs = {v.thin_prism[0], v.thin_prism[1], v.thin_prism[2], v.thin_prism[3]};
            const ThinPrismFisheyeCameraModel<> model(p);
            body(model);
        } else if (v.model == CameraModelType::EQUIRECTANGULAR) {
            EquirectangularCameraModel::Parameters p = {};
            p.resolution = {v.width, v.height};
            p.shutter_type = ShutterType::GLOBAL;
            const EquirectangularCameraModel model(p);
            body(model);
        } else if (v.has_distortion) {
            OpenCVPinholeCameraModel<>::Parameters p = {};
            p.resolution = {v.width, v.height};
            p.shutter_type = v.shutter;
            p.principal_point = {v.cx, v.cy};
            p.focal_length = {v.fx, v.fy};
            p.radial_coeffs = {v.radial[0], v.radial[1], v.radial[2], v.radial[3], v.radial[4], v.radial[5]};
            p.tangential_coeffs = {v.tangential[0], v.tangential[1]};
            p.thin_prism_coeffs = {v.thin_prism[0], v.thin_prism[1], v.thin_prism[2], v.thin_prism[3]};
            const OpenCVPinholeCameraModel<> model(p);
            body(model);
        } else {
            PerfectPinholeCameraModel::Parameters p = {};
            p.resolution = {v.width, v.height};
            p.shutter_type = v.shutter;
            p.principal_point = {v.cx, v.cy};
            p.focal_length = {v.fx, v.fy};
            const PerfectPinholeCameraModel model(p);
            body(model);
        }
    }

    struct Pixel {
        uint32_t x = 0; // pixel the point lands on
        uint32_t y = 0;
        float u = 0.f; // where in the image, with pixel x spanning [x, x + 1)
        float v = 0.f;
        float range = 0.f;
        bool valid = false;
    };

    // The range is what the depth channel holds: camera z for pinhole, else distance.
    template <class Model>
    __device__ __forceinline__ Pixel project(const Model& model, const TsdfView& v, const RollingShutterParameters& readout,
                                             const glm::fvec3& world) {
        const float* m = v.viewmat;
        const glm::fvec3 p(m[0] * world.x + m[1] * world.y + m[2] * world.z + m[3],
                           m[4] * world.x + m[5] * world.y + m[6] * world.z + m[7],
                           m[8] * world.x + m[9] * world.y + m[10] * world.z + m[11]);
        Pixel out;
        out.range = v.model == CameraModelType::PINHOLE ? p.z : glm::length(p);
        if (!(out.range > kProjectMinRange))
            return out;
        const auto image = model.template world_point_to_image_point_shutter_pose<>(world, readout, kProjectReadoutMargin);
        if (!image.valid_flag)
            return out;
        const float u = floorf(image.imagePoint.x), w = floorf(image.imagePoint.y);
        if (u < 0.f || w < 0.f || u >= static_cast<float>(v.width) || w >= static_cast<float>(v.height))
            return out;
        out.u = image.imagePoint.x;
        out.v = image.imagePoint.y;
        out.x = static_cast<uint32_t>(u);
        out.y = static_cast<uint32_t>(w);
        out.valid = true;
        return out;
    }

    __device__ __forceinline__ RollingShutterParameters readout_of(const TsdfView& v) {
        return v.shutter == ShutterType::GLOBAL ? RollingShutterParameters(v.viewmat, nullptr)
                                                : RollingShutterParameters(v.readout0, v.readout1);
    }

} // namespace gsplat_lfs
