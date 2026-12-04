/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cooperative_groups.h>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <new>
#include <stdexcept>

#include "Cameras.cuh"
#include "Common.h"
#include "Projection.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    // Pixels per world unit along two directions perpendicular to the view ray through the splat centre, from the
    // camera model's own projection: forward differences with a step of 1e-3 of the distance. Zero if a point fails.
    template <class CameraModel>
    inline __device__ glm::fmat2 view_plane_jacobian(
        CameraModel const& camera_model, RollingShutterParameters const& rs_params, const float margin,
        const glm::fvec3& mean, const glm::fvec3& mean_c, const glm::fquat& world_to_camera) {
        const glm::fvec3 dir = glm::normalize(mean_c);
        const glm::fvec3 u_c = glm::normalize(glm::cross(dir, fabsf(dir.x) < 0.9f ? glm::fvec3(1.f, 0.f, 0.f) : glm::fvec3(0.f, 1.f, 0.f)));
        const glm::fquat camera_to_world = glm::inverse(world_to_camera);
        const float h = 1e-3f * glm::length(mean_c);
        auto project = [&](const glm::fvec3& point) {
            return camera_model.template world_point_to_image_point_shutter_pose<>(point, rs_params, margin);
        };
        const auto p0 = project(mean);
        const auto pu = project(mean + h * glm::rotate(camera_to_world, u_c));
        const auto pv = project(mean + h * glm::rotate(camera_to_world, glm::cross(dir, u_c)));
        if (!p0.valid_flag || !pu.valid_flag || !pv.valid_flag)
            return glm::fmat2(0.f);
        return glm::fmat2((pu.imagePoint - p0.imagePoint) / h, (pv.imagePoint - p0.imagePoint) / h);
    }

    // sqrt(N(s) / N(s')): N is the determinant of the splat's covariance marginalised perpendicular to the view
    // direction d (splat frame), so the factor keeps the splat's integrated contribution when every squared scale
    // grows by sigma2. Written without divisions so needle-thin splats stay finite.
    inline __device__ float mip_compensation(const vec3 scale, const vec4 quat, const vec3 view_dir, const float sigma2) {
        const vec3 d = glm::transpose(quat_to_rotmat(quat)) * view_dir;
        const vec3 a = scale * scale;
        const vec3 b = a + sigma2;
        const float n = d.x * d.x * a.y * a.z + d.y * d.y * a.x * a.z + d.z * d.z * a.x * a.y;
        const float n_dilated = d.x * d.x * b.y * b.z + d.y * d.y * b.x * b.z + d.z * d.z * b.x * b.y;
        return n_dilated > 0.f ? sqrtf(n / n_dilated) : 1.f;
    }

    enum class UtCameraTag {
        PERFECT_PINHOLE,
        OPENCV_PINHOLE,
        FISHEYE,
        EQUIRECTANGULAR,
        THIN_PRISM_FISHEYE
    };

    template <UtCameraTag kCamTag>
    struct UtCameraModelSelector;
    template <>
    struct UtCameraModelSelector<UtCameraTag::PERFECT_PINHOLE> {
        using Type = PerfectPinholeCameraModel;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::OPENCV_PINHOLE> {
        using Type = OpenCVPinholeCameraModel<>;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::FISHEYE> {
        using Type = OpenCVFisheyeCameraModel<>;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::EQUIRECTANGULAR> {
        using Type = EquirectangularCameraModel;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::THIN_PRISM_FISHEYE> {
        using Type = ThinPrismFisheyeCameraModel<>;
    };

    template <typename scalar_t, UtCameraTag kCamTag, bool kRollingShutter, bool kCullOnly>
    __global__ void projection_ut_3dgs_fused_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t count,
        const int32_t* __restrict__ vis_gids,  // [count] or nullptr for dense
        const bool calc_mip,
        const scalar_t* __restrict__ means,     // [N, 3]
        const scalar_t* __restrict__ quats,     // [N, 4]
        const scalar_t* __restrict__ scales,    // [N, 3]
        const scalar_t* __restrict__ opacities, // [N] optional
        const scalar_t* __restrict__ viewmats0, // [C, 4, 4]
        const scalar_t* __restrict__ viewmats1, // [C, 4, 4] optional for rolling shutter
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const uint32_t image_width,
        const uint32_t image_height,
        const float eps2d,
        const float near_plane,
        const float far_plane,
        const float radius_clip,
        // uncented transform
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,     // [C, 6] or [C, 4] optional
        const scalar_t* __restrict__ tangential_coeffs, // [C, 2] optional
        const scalar_t* __restrict__ thin_prism_coeffs, // [C, 2] optional
        // outputs
        uint8_t* __restrict__ vis_mask,       // [count] when kCullOnly
        int32_t* __restrict__ radii,          // [C, N, 2] or [count, 2]
        scalar_t* __restrict__ means2d,       // [C, N, 2] or [count, 2]
        scalar_t* __restrict__ depths,        // [C, N] or [count]
        scalar_t* __restrict__ conics,        // [C, N, 3] or [count, 3]
        scalar_t* __restrict__ compensations, // [C, N] or [count] optional
        scalar_t* __restrict__ dilations      // [C, N] or [count] optional: mip filter on, world variance added to s^2
    ) {
        using CameraModelT = typename UtCameraModelSelector<kCamTag>::Type;

        const uint32_t cid = (vis_gids != nullptr) ? 0u : blockIdx.y;
        const uint32_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;

        __shared__ alignas(RollingShutterParameters) unsigned char s_rs_storage[sizeof(RollingShutterParameters)];
        __shared__ alignas(ShutterPose) unsigned char s_pose_storage[sizeof(ShutterPose)];
        __shared__ alignas(CameraModelT) unsigned char s_cam_storage[sizeof(CameraModelT)];
        __shared__ float s_tile_offset_x;
        __shared__ float s_tile_offset_y;

        if (threadIdx.x == 0) {
            const float* const vm0 = viewmats0 + cid * 16;
            const float* const vm1 = (kRollingShutter && viewmats1 != nullptr) ? (viewmats1 + cid * 16) : nullptr;
            auto* const rs_ptr = new (s_rs_storage) RollingShutterParameters(vm0, vm1);
            const ShutterPose mid_pose = interpolate_shutter_pose(0.5f, *rs_ptr);
            new (s_pose_storage) ShutterPose(mid_pose);

            const vec2 focal_length = {Ks[cid * 9 + 0], Ks[cid * 9 + 4]};
            const vec2 principal_point = {Ks[cid * 9 + 2], Ks[cid * 9 + 5]};
            s_tile_offset_x = 0.f;
            s_tile_offset_y = 0.f;

            if constexpr (kCamTag == UtCameraTag::PERFECT_PINHOLE) {
                PerfectPinholeCameraModel::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                new (s_cam_storage) PerfectPinholeCameraModel(cm_params);
            } else if constexpr (kCamTag == UtCameraTag::OPENCV_PINHOLE) {
                OpenCVPinholeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 6>(radial_coeffs + cid * 6);
                }
                if (tangential_coeffs != nullptr) {
                    cm_params.tangential_coeffs = make_array<float, 2>(tangential_coeffs + cid * 2);
                }
                if (thin_prism_coeffs != nullptr) {
                    cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                }
                new (s_cam_storage) OpenCVPinholeCameraModel(cm_params);
            } else if constexpr (kCamTag == UtCameraTag::FISHEYE) {
                OpenCVFisheyeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                }
                new (s_cam_storage) OpenCVFisheyeCameraModel(cm_params);
            } else if constexpr (kCamTag == UtCameraTag::EQUIRECTANGULAR) {
                const uint32_t full_image_width = static_cast<uint32_t>(focal_length.x);
                const uint32_t full_image_height = static_cast<uint32_t>(focal_length.y);
                s_tile_offset_x = principal_point.x;
                s_tile_offset_y = principal_point.y;
                assert(full_image_width >= image_width && "full_image_width must be >= image_width");
                assert(full_image_height >= image_height && "full_image_height must be >= image_height");
                EquirectangularCameraModel::Parameters cm_params = {};
                cm_params.resolution = {full_image_width, full_image_height};
                new (s_cam_storage) EquirectangularCameraModel(cm_params);
            } else {
                ThinPrismFisheyeCameraModel<>::Parameters cm_params = {};
                cm_params.resolution = {image_width, image_height};
                cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                cm_params.principal_point = {principal_point.x, principal_point.y};
                cm_params.focal_length = {focal_length.x, focal_length.y};
                if (radial_coeffs != nullptr) {
                    cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                }
                if (thin_prism_coeffs != nullptr) {
                    cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                }
                new (s_cam_storage) ThinPrismFisheyeCameraModel(cm_params);
            }
        }
        __syncthreads();

        if (out_idx >= count) {
            return;
        }
        const uint32_t gid = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[out_idx]) : out_idx;
        const uint32_t idx = (vis_gids != nullptr) ? out_idx : (cid * N + gid);
        auto write_culled = [&]() {
            if constexpr (kCullOnly) {
                vis_mask[idx] = 0u;
            } else {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
            }
        };

        // Mip compensation is always <= 1, so raw opacity below ALPHA_THRESHOLD can never survive.
        if (opacities != nullptr && activated_opacity(opacities[gid]) < ALPHA_THRESHOLD) {
            write_culled();
            return;
        }

        const auto& rs_params = *reinterpret_cast<const RollingShutterParameters*>(s_rs_storage);
        const auto& shutter_pose = *reinterpret_cast<const ShutterPose*>(s_pose_storage);
        const auto& camera_model = *reinterpret_cast<const CameraModelT*>(s_cam_storage);

        // shift pointers to the current gaussian
        const glm::fvec3 mean = glm::make_vec3(means + gid * 3);
        const glm::fvec3 scale_raw = glm::make_vec3(scales + gid * 3);
        const glm::fvec3 scale = glm::fvec3(
            expf(scale_raw.x), expf(scale_raw.y), expf(scale_raw.z));
        glm::fquat quat = glm::fquat{
            quats[gid * 4 + 0],
            quats[gid * 4 + 1],
            quats[gid * 4 + 2],
            quats[gid * 4 + 3]}; // w,x,y,z quaternion
        quat = glm::normalize(quat);

        // transform Gaussian center to camera space
        const vec3 mean_c = glm::rotate(shutter_pose.q, mean) + shutter_pose.t;
        constexpr bool kIsPinhole =
            (kCamTag == UtCameraTag::PERFECT_PINHOLE || kCamTag == UtCameraTag::OPENCV_PINHOLE);
        const float depth = kIsPinhole ? mean_c.z : glm::length(mean_c);
        if (depth < near_plane || depth > far_plane) {
            write_culled();
            return;
        }

        // projection using unscented transform
        glm::fmat2 J(0.f); // mip filter: pixels per world unit at the splat
        if (calc_mip) {
            J = view_plane_jacobian(camera_model, rs_params, ut_params.in_image_margin_factor, mean, mean_c, shutter_pose.q);
        }
        ImageGaussianReturn image_gaussian_return = world_gaussian_to_image_gaussian_unscented_transform_shutter_pose(
            camera_model, rs_params, ut_params, mean, scale, quat);
        if constexpr (kCamTag == UtCameraTag::EQUIRECTANGULAR) {
            image_gaussian_return.mean.x -= s_tile_offset_x;
            image_gaussian_return.mean.y -= s_tile_offset_y;
        }

        const glm::fvec2 mean2d = image_gaussian_return.mean;
        glm::fmat2 covar2d = image_gaussian_return.covariance;
        const bool valid_ut = image_gaussian_return.valid;
        if (!valid_ut) {
            write_culled();
            return;
        }

        // Mip filter: eps2d px^2 in the image is the isotropic world variance sigma2 = eps2d / |det J| at the
        // splat. The ray kernels add it to every squared scale; the bounds take its largest image eigenvalue.
        float sigma2 = 0.f;
        float blur = eps2d;
        if (calc_mip) {
            const float det_J = J[0][0] * J[1][1] - J[1][0] * J[0][1];
            const float variance = eps2d / fabsf(det_J);
            if (isfinite(variance)) {
                const glm::fmat2 JJt = J * glm::transpose(J);
                const float half_trace = 0.5f * (JJt[0][0] + JJt[1][1]);
                sigma2 = variance;
                blur = max(eps2d, variance * (half_trace + sqrtf(max(0.f, half_trace * half_trace - det_J * det_J))));
            }
        }

        float compensation;
        float det = add_blur(blur, covar2d, compensation);
        if (det <= 0.f) {
            write_culled();
            return;
        }

        // compute the inverse of the 2d covariance
        mat2 covar2d_inv = glm::inverse(covar2d);

        if (calc_mip) {
            const vec3 view_dir = glm::rotate(glm::inverse(shutter_pose.q), glm::normalize(mean_c));
            compensation = mip_compensation(scale, vec4(quat.w, quat.x, quat.y, quat.z), view_dir, sigma2);
        }

        float extend = 3.33f;
        if (opacities != nullptr) {
            float opacity = activated_opacity(opacities[gid]);
            opacity *= compensation;
            if (opacity < ALPHA_THRESHOLD) {
                write_culled();
                return;
            }
            // Compute opacity-aware bounding box.
            // https://arxiv.org/pdf/2402.00525 Section B.2
            extend = min(extend, sqrt(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
        }

        // compute tight rectangular bounding box (non differentiable)
        // https://arxiv.org/pdf/2402.00525
        float b = 0.5f * (covar2d[0][0] + covar2d[1][1]);
        float tmp = sqrtf(max(0.01f, b * b - det));
        float v1 = b + tmp; // larger eigenvalue
        float r1 = extend * sqrtf(v1);
        float radius_x = ceilf(min(extend * sqrtf(covar2d[0][0]), r1));
        float radius_y = ceilf(min(extend * sqrtf(covar2d[1][1]), r1));

        if (radius_x <= radius_clip && radius_y <= radius_clip) {
            write_culled();
            return;
        }

        // mask out gaussians outside the image region
        if (mean2d.x + radius_x <= 0 || mean2d.x - radius_x >= image_width ||
            mean2d.y + radius_y <= 0 || mean2d.y - radius_y >= image_height) {
            write_culled();
            return;
        }

        // write to outputs
        if constexpr (kCullOnly) {
            vis_mask[idx] = 1u;
        } else {
            radii[idx * 2] = (int32_t)radius_x;
            radii[idx * 2 + 1] = (int32_t)radius_y;
            means2d[idx * 2] = mean2d.x;
            means2d[idx * 2 + 1] = mean2d.y;
            depths[idx] = depth;
            conics[idx * 3] = covar2d_inv[0][0];
            conics[idx * 3 + 1] = covar2d_inv[0][1];
            conics[idx * 3 + 2] = covar2d_inv[1][1];
            if (compensations != nullptr) {
                compensations[idx] = compensation;
            }
            if (dilations != nullptr) {
                dilations[idx] = sigma2;
            }
        }
    }

    namespace {
        template <bool kCullOnly>
        void launch_projection_ut_dispatch(
            const float* means,
            const float* quats,
            const float* scales,
            const float* opacities,
            const float* viewmats0,
            const float* viewmats1,
            const float* Ks,
            uint32_t N,
            uint32_t C,
            uint32_t count,
            const int32_t* vis_gids,
            bool calc_mip,
            uint32_t image_width,
            uint32_t image_height,
            float eps2d,
            float near_plane,
            float far_plane,
            float radius_clip,
            CameraModelType camera_model,
            const UnscentedTransformParameters& ut_params,
            ShutterType rs_type,
            const float* radial_coeffs,
            const float* tangential_coeffs,
            const float* thin_prism_coeffs,
            uint8_t* vis_mask,
            int32_t* radii,
            float* means2d,
            float* depths,
            float* conics,
            float* compensations,
            float* dilations,
            cudaStream_t stream) {
            if (count == 0 || C == 0) {
                return;
            }
            dim3 threads(256);
            dim3 grid((count + threads.x - 1) / threads.x, C);
            const bool rolling = (rs_type != ShutterType::GLOBAL && viewmats1 != nullptr);
            auto launch_cam = [&]<UtCameraTag kCamTag, bool kRolling>() {
                projection_ut_3dgs_fused_kernel<float, kCamTag, kRolling, kCullOnly>
                    <<<grid, threads, 0, stream>>>(
                        C, N, count, vis_gids, calc_mip,
                        means, quats, scales, opacities,
                        viewmats0, viewmats1, Ks,
                        image_width, image_height,
                        eps2d, near_plane, far_plane, radius_clip,
                        ut_params, rs_type,
                        radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                        vis_mask, radii, means2d, depths, conics, compensations, dilations);
                if constexpr (kCullOnly) {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_cull");
                } else {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_fused");
                }
            };
            auto dispatch_cam = [&]<UtCameraTag kCamTag>() {
                if (rolling)
                    launch_cam.template operator()<kCamTag, true>();
                else
                    launch_cam.template operator()<kCamTag, false>();
            };
            if (camera_model == CameraModelType::PINHOLE) {
                if (radial_coeffs == nullptr && tangential_coeffs == nullptr && thin_prism_coeffs == nullptr)
                    dispatch_cam.template operator()<UtCameraTag::PERFECT_PINHOLE>();
                else
                    dispatch_cam.template operator()<UtCameraTag::OPENCV_PINHOLE>();
            } else if (camera_model == CameraModelType::FISHEYE) {
                dispatch_cam.template operator()<UtCameraTag::FISHEYE>();
            } else if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                dispatch_cam.template operator()<UtCameraTag::EQUIRECTANGULAR>();
            } else if (camera_model == CameraModelType::THIN_PRISM_FISHEYE) {
                dispatch_cam.template operator()<UtCameraTag::THIN_PRISM_FISHEYE>();
            } else {
                assert(false);
            }
        }

        __global__ void scatter_gid_to_vis_kernel(
            const int32_t* __restrict__ vis_gids,
            const uint32_t nnz,
            int32_t* __restrict__ gid_to_vis) {
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= nnz) {
                return;
            }
            gid_to_vis[vis_gids[vid]] = static_cast<int32_t>(vid);
        }
    } // namespace

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream) {
        if (N == 0) {
            return 0;
        }
        size_t temp_bytes = 0;
        cub::CountingInputIterator<int32_t> counting(0);
        LFS_CUDA_CHECK_MSG(
            cub::DeviceSelect::Flagged(
                nullptr, temp_bytes, counting, static_cast<const uint8_t*>(nullptr),
                static_cast<int32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                static_cast<int64_t>(N), stream),
            "cub::DeviceSelect::Flagged workspace query");
        return temp_bytes;
    }

    void projection_ut_3dgs_cull_and_select(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream) {
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(d_nnz_out, 0, sizeof(uint32_t), stream),
            "gsplat vis select zero nnz");
        if (N == 0) {
            return;
        }
        launch_projection_ut_dispatch<true>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, 1u, N, nullptr, calc_compensations,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            vis_mask, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            stream);
        cub::CountingInputIterator<int32_t> counting(0);
        size_t storage_bytes = cub_ws_bytes;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceSelect::Flagged(
                cub_ws, storage_bytes, counting, vis_mask,
                vis_gids_out, d_nnz_out, static_cast<int64_t>(N), stream),
            "cub::DeviceSelect::Flagged");
    }

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream) {
        if (N == 0 || gid_to_vis == nullptr) {
            return;
        }
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(gid_to_vis, 0xff, static_cast<size_t>(N) * sizeof(int32_t), stream),
            "gsplat scatter_gid_to_vis fill -1");
        if (nnz == 0 || vis_gids == nullptr) {
            return;
        }
        const uint32_t blocks = (nnz + 255u) / 256u;
        scatter_gid_to_vis_kernel<<<blocks, 256, 0, stream>>>(vis_gids, nnz, gid_to_vis);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.scatter_gid_to_vis");
    }

    void launch_projection_ut_3dgs_fused_kernel(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter (can be nullptr)
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        CameraModelType camera_model,
        // uncented transform
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6] or [C, 4] optional (can be nullptr)
        const float* tangential_coeffs, // [C, 2] optional (can be nullptr)
        const float* thin_prism_coeffs, // [C, 2] optional (can be nullptr)
        // outputs
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional (can be nullptr)
        float* dilations,     // [C, N] or [count] optional (can be nullptr)
        cudaStream_t stream,
        uint32_t count,
        const int32_t* vis_gids,
        bool calc_compensations) {
        if (vis_gids != nullptr && C != 1u) {
            throw std::invalid_argument("launch_projection_ut_3dgs_fused_kernel: compacted vis_gids requires C == 1");
        }
        const uint32_t effective_count = (vis_gids != nullptr) ? count : N;
        const bool calc_mip = calc_compensations || (dilations != nullptr);
        launch_projection_ut_dispatch<false>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, C, effective_count, vis_gids, calc_mip,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            nullptr, radii, means2d, depths, conics, compensations, dilations,
            stream);
    }

} // namespace gsplat_lfs
