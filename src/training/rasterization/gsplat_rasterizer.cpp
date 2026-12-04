/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gsplat_rasterizer.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda/sh_layout.cuh"
#include "core/cuda_error.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/splat_exportable_storage.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "gsplat/GeometryFeatures.h"
#include "gsplat/Intersect.h"
#include "gsplat/Ops.h"
#include "lfs/training/splat_dilation.hpp"
#include "phase_arena.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/grad_alpha.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstring>
#include <cuda_runtime.h>
#include <format>
#include <spdlog/spdlog.h>
#include <stdexcept>

namespace lfs::training {

    namespace {
        struct PinnedDeviceFloats {
            float* pinned = nullptr;
            size_t pinned_cap = 0;
            size_t bump = 0;

            void release() noexcept {
                if (pinned) {
                    (void)cudaFreeHost(pinned);
                    pinned = nullptr;
                    pinned_cap = 0;
                    bump = 0;
                }
            }

            ~PinnedDeviceFloats() { release(); }

            void begin_frame() {
                bump = 0;
                // K(9) + radial(6) + tangential(2) + thin-prism(4) + rolling-shutter poses(32)
                ensure_pinned(64);
            }

            void ensure_pinned(size_t n) {
                if (n <= pinned_cap && pinned) {
                    return;
                }
                float* next = nullptr;
                LFS_CUDA_CHECK(cudaMallocHost(&next, n * sizeof(float)));
                if (pinned) {
                    if (bump > 0) {
                        std::memcpy(next, pinned, bump * sizeof(float));
                    }
                    (void)cudaFreeHost(pinned);
                }
                pinned = next;
                pinned_cap = n;
            }

            void copy_to(core::Tensor& dest, const float* src, size_t n, cudaStream_t stream) {
                if (n == 0) {
                    dest = {};
                    return;
                }
                ensure_pinned(bump + n);
                float* const slot = pinned + bump;
                bump += n;
                std::memcpy(slot, src, n * sizeof(float));
                if (!dest.is_valid() || dest.numel() < n) {
                    dest = core::Tensor::empty(
                        {n}, core::Device::CUDA, core::DataType::Float32);
                }
                if (dest.stream() != stream) {
                    dest.set_stream(stream);
                }
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    dest.ptr<float>(), slot, n * sizeof(float),
                    cudaMemcpyHostToDevice, stream));
            }
        };

        struct CachedShutterWindowPose {
            std::uint64_t pose_version = 0;
            int full_extent = 0;
            int offset = 0;
            int extent = 0;
            core::RollingShutterMotion motion{};
            std::array<float, 32> packed{};
        };

        struct UnitRayCacheKey {
            int camera_model = 0;
            uint32_t width = 0;
            uint32_t height = 0;
            float fx = 0.0f;
            float fy = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            std::array<float, 6> radial{};
            std::array<float, 4> aux{};

            bool operator==(const UnitRayCacheKey&) const = default;
        };

        struct UnitRayCacheEntry {
            UnitRayCacheKey key{};
            core::Tensor rays;
            uint64_t last_used = 0;
        };

        struct GsplatThreadLocalCaches {
            PinnedDeviceFloats staging;
            core::Tensor K;
            core::Tensor radial;
            core::Tensor tangential;
            core::Tensor thin_prism;
            core::Tensor shutter_viewmats;
            core::Tensor image_chw;
            core::Tensor alpha_chw;
            core::Tensor depth_chw;
            core::Tensor median_depth_chw;
            core::Tensor median_ids_hw;
            core::Tensor median_deltas_hw;
            core::Tensor camera_rays;
            core::Tensor geometry_bg;
            core::Tensor tile_sub_masks;
            std::unordered_map<int, CachedShutterWindowPose> shutter_poses;
            std::vector<UnitRayCacheEntry> unit_rays_cache;
            uint64_t unit_rays_clock = 0;
            uint32_t* h_nnz_pinned = nullptr;

            ~GsplatThreadLocalCaches() {
                if (h_nnz_pinned) {
                    (void)cudaFreeHost(h_nnz_pinned);
                    h_nnz_pinned = nullptr;
                }
            }
        };

        thread_local GsplatThreadLocalCaches gsplat_thread_caches;
    } // namespace

    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        core::Camera& viewpoint_camera,
        core::SplatData& gaussian_model,
        core::Tensor& bg_color,
        int tile_x_offset,
        int tile_y_offset,
        int tile_width,
        int tile_height,
        float scaling_modifier,
        bool mip_filter,
        GsplatRenderMode render_mode,
        bool use_gut,
        const core::Tensor& bg_image,
        const core::Tensor& pixel_weights,
        float* median_depth_in,
        uint32_t cull_margin,
        bool enable_sb) {

        // Begin arena frame for memory allocation
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        uint64_t frame_id = arena.begin_frame(core::getCurrentCUDAStream());
        try {

            // Full image dimensions
            const uint32_t full_image_height = static_cast<uint32_t>(viewpoint_camera.image_height());
            const uint32_t full_image_width = static_cast<uint32_t>(viewpoint_camera.image_width());

            // Render dimensions (0 = full image)
            const uint32_t image_width = (tile_width > 0) ? static_cast<uint32_t>(tile_width) : full_image_width;
            const uint32_t image_height = (tile_height > 0) ? static_cast<uint32_t>(tile_height) : full_image_height;

            const float* viewmat_ptr = viewpoint_camera.world_view_transform_ptr();

            // Prepared undistortion already supplies pinhole intrinsics and undistorted images.
            // Ignore the retained camera model and coefficients to avoid applying distortion twice.
            const bool undistorted = viewpoint_camera.is_undistort_prepared();
            const ::CameraModelType camera_model = undistorted ? CameraModelType::PINHOLE : static_cast<::CameraModelType>(static_cast<int>(viewpoint_camera.camera_model_type()));

            // Build K directly from intrinsics to avoid extra CUDA->CPU->CUDA roundtrips.
            const auto [fx, fy, cx, cy] = viewpoint_camera.get_intrinsics();
            float k00 = fx;
            float k11 = fy;
            float k02 = cx - static_cast<float>(tile_x_offset);
            float k12 = cy - static_cast<float>(tile_y_offset);

            // For equirectangular cameras in tile mode, encode tile info in K matrix.
            // The CUDA kernels read these values as:
            //   K[0][0] (focal_length.x) = full_image_width
            //   K[1][1] (focal_length.y) = full_image_height
            //   K[0][2] (principal_point.x) = tile_x_offset
            //   K[1][2] (principal_point.y) = tile_y_offset
            if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                k00 = static_cast<float>(full_image_width);
                k11 = static_cast<float>(full_image_height);
                k02 = static_cast<float>(tile_x_offset);
                k12 = static_cast<float>(tile_y_offset);
            }

            core::Tensor K_tensor;

            // Raw parameters: kernels apply sigmoid/exp/normalize internally.
            auto ensure_contiguous = [](core::Tensor t) -> core::Tensor {
                return t.is_contiguous() ? t : t.contiguous();
            };
            auto means = ensure_contiguous(gaussian_model.get_means());
            auto opacities = ensure_contiguous(gaussian_model.opacity_raw());
            auto scales = ensure_contiguous(gaussian_model.scaling_raw());
            auto quats = ensure_contiguous(gaussian_model.rotation_raw());
            auto sh0 = ensure_contiguous(gaussian_model.sh0());
            auto shN = ensure_contiguous(gaussian_model.shN());
            const uint32_t sh_degree = static_cast<uint32_t>(gaussian_model.get_active_sh_degree());
            const uint32_t sh_layout_degree =
                static_cast<uint32_t>(gaussian_model.get_max_sh_degree());
            const bool sb_active = enable_sb && gaussian_model.has_spherical_beta();
            const uint32_t sb_lobes =
                sb_active ? static_cast<uint32_t>(gaussian_model.get_sb_lobes()) : 0u;
            core::Tensor sb_params =
                sb_active ? ensure_contiguous(gaussian_model.sb_params_raw()) : core::Tensor{};

            // Squeeze opacities if needed
            if (opacities.ndim() == 2 && opacities.shape()[1] == 1) {
                opacities = opacities.squeeze(-1);
                if (!opacities.is_contiguous()) {
                    opacities = opacities.contiguous();
                }
            }

            core::pin_operands({&means, &opacities, &scales, &quats, &sh0, &shN, &sb_params});

            // Current-stream-first (the caller's guard), tensor stream as
            // fallback — matches the lib-wide rule and the begin_frame stream,
            // so a metrics-thread render lands its kernels and consumers on the
            // same stream as the arena frame.
            const cudaStream_t fwd_stream = core::getCurrentCUDAStream()
                                                ? core::getCurrentCUDAStream()
                                                : means.stream();

            const std::array<float, 9> K_host = {
                k00, 0.0f, k02,
                0.0f, k11, k12,
                0.0f, 0.0f, 1.0f};
            gsplat_thread_caches.staging.begin_frame();
            gsplat_thread_caches.staging.copy_to(
                gsplat_thread_caches.K, K_host.data(), 9, fwd_stream);
            K_tensor = gsplat_thread_caches.K;

            // Get raw pointers
            const float* means_ptr = means.ptr<float>();
            const float* opacities_ptr = opacities.ptr<float>();
            const float* scales_ptr = scales.ptr<float>();
            const float* quats_ptr = quats.ptr<float>();
            const float* sh0_ptr = sh0.ptr<float>();
            // The SH kernels read q16 shN in place, like the FastGS path.
            gsplat_lfs::ShRestSource shN_source;
            if (sh_degree > 0 && shN.is_valid() && shN.numel() > 0) {
                if (gaussian_model.shN_value_quantized() &&
                    gaussian_model.shN_value_bounds().is_valid()) {
                    const auto q16 = lfs::core::resolve_q16_bind_ptrs(gaussian_model);
                    shN_source.q16_codes = reinterpret_cast<const std::uint16_t*>(q16.codes);
                    shN_source.q16_bounds = q16.bounds;
                    shN_source.q16_cells = q16.n_cells_per_prim;
                } else {
                    if (shN.dtype() != core::DataType::Float32) {
                        LOG_ERROR(
                            "gsplat SH-rest requires Float32 or valid q16 codes+bounds; "
                            "refusing to reinterpret non-Float32 storage");
                        throw std::runtime_error(
                            "gsplat_rasterize_forward: unsupported SH-rest storage; "
                            "expected Float32 or valid q16 codes+bounds");
                    }
                    shN_source.f32_swizzled = shN.ptr<float>();
                }
            }

            // Background color and image pointers
            // bg_color and bg_image are mutually exclusive - use one or the other
            const bool use_bg_image = bg_image.is_valid() && !bg_image.is_empty();
            // The kernels read the background with the strides of the rendered region.
            if (use_bg_image &&
                (bg_image.ndim() != 3 || bg_image.shape()[0] != 3 || bg_image.shape()[1] != image_height ||
                 bg_image.shape()[2] != image_width)) {
                throw std::runtime_error(std::format(
                    "gsplat_rasterize_forward: background image {} does not match the {}x{} render",
                    bg_image.shape().str(), image_width, image_height));
            }
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image - passed directly to gsplat kernel
                core::pin_operands({&bg_image});
                bg_image_ptr = bg_image.ptr<float>();
            } else if (bg_color.is_valid() && bg_color.numel() > 0) {
                core::pin_operands({&bg_color});
                bg_color_ptr = bg_color.ptr<float>();
            }

            // Settings
            const float eps2d = mip_filter ? kMipFilterDilation : kSplatDilation;
            constexpr float near_plane = 0.01f;
            constexpr float far_plane = 10000.0f;
            constexpr float radius_clip = 0.0f;
            constexpr uint32_t tile_size = 16;
            const bool calc_compensations = mip_filter;
            const float* K_ptr = K_tensor.ptr<float>();

            // Distortion coefficients. CPU tensors are uploaded through the
            // persistent pinned staging (distinct slots from K). Device tensors
            // are reused as-is.
            const core::Tensor radial_dist = viewpoint_camera.radial_distortion();
            const core::Tensor tangential_dist = viewpoint_camera.tangential_distortion();
            core::Tensor radial_cuda, tangential_cuda, thin_prism_cuda;
            const float* radial_ptr = nullptr;
            const float* tangential_ptr = nullptr;
            const float* thin_prism_ptr = nullptr;
            std::array<float, 6> radial_host{};
            std::array<float, 4> aux_host{};
            bool dist_on_host = (!radial_dist.is_valid() || radial_dist.numel() == 0 ||
                                 radial_dist.device() == core::Device::CPU) &&
                                (!tangential_dist.is_valid() || tangential_dist.numel() == 0 ||
                                 tangential_dist.device() == core::Device::CPU);

            auto upload_fixed_dist = [&](const core::Tensor& src, const size_t fixed_size,
                                         core::Tensor& dest, float* host_out) {
                if (!src.is_valid() || src.numel() == 0) {
                    dest = {};
                    return;
                }
                if (src.ndim() != 1 || src.dtype() != core::DataType::Float32 ||
                    src.numel() > fixed_size) {
                    throw std::runtime_error("Invalid camera distortion coefficient tensor");
                }
                const size_t copy_n = src.numel();
                if (src.device() == core::Device::CUDA && src.is_contiguous() &&
                    copy_n == fixed_size) {
                    dest = src;
                    if (dest.stream() != fwd_stream) {
                        dest.set_stream(fwd_stream);
                    }
                    return;
                }
                core::Tensor host = src;
                if (!host.is_contiguous()) {
                    host = host.contiguous();
                }
                if (host.device() != core::Device::CPU) {
                    host = host.cpu();
                }
                std::array<float, 6> padded{};
                std::memcpy(padded.data(), host.ptr<float>(), copy_n * sizeof(float));
                if (host_out != nullptr) {
                    std::memcpy(host_out, padded.data(), fixed_size * sizeof(float));
                }
                gsplat_thread_caches.staging.copy_to(
                    dest, padded.data(), fixed_size, fwd_stream);
            };

            if (!undistorted) {
                switch (camera_model) {
                case CameraModelType::THIN_PRISM_FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        if (radial_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 4, gsplat_thread_caches.radial, radial_host.data());
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four tangential and prism coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 4, gsplat_thread_caches.thin_prism, aux_host.data());
                        thin_prism_cuda = gsplat_thread_caches.thin_prism;
                    }
                    break;
                case CameraModelType::FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        upload_fixed_dist(radial_dist, 4, gsplat_thread_caches.radial, radial_host.data());
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    break;
                case CameraModelType::PINHOLE: {
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        const size_t radial_count = radial_dist.numel();
                        if (radial_count > 3 && radial_count != 6) {
                            throw std::runtime_error(
                                "Pinhole cameras require at most three polynomial radial coefficients or six rational radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 6, gsplat_thread_caches.radial, radial_host.data());
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 2) {
                            throw std::runtime_error(
                                "Pinhole cameras require two tangential coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 2, gsplat_thread_caches.tangential, aux_host.data());
                        tangential_cuda = gsplat_thread_caches.tangential;
                    }
                    break;
                }
                default:
                    break;
                }
            }
            if (radial_cuda.is_valid() && radial_cuda.numel() > 0) {
                radial_ptr = radial_cuda.ptr<float>();
            }
            if (tangential_cuda.is_valid() && tangential_cuda.numel() > 0) {
                tangential_ptr = tangential_cuda.ptr<float>();
            }
            if (thin_prism_cuda.is_valid() && thin_prism_cuda.numel() > 0) {
                thin_prism_ptr = thin_prism_cuda.ptr<float>();
            }

            // Rolling shutter: gsplat interpolates between the first and last readout line
            // of the render window, and the reference pose keeps view directions and per-splat
            // features. Undistorted images have no readout lines, and the equirectangular
            // projection has no shutter type.
            const auto& shutter_motion = viewpoint_camera.rolling_shutter();
            core::Tensor shutter_viewmats;
            const float* shutter_viewmats_ptr = nullptr;
            ShutterType shutter_type = ShutterType::GLOBAL;
            if (shutter_motion && !undistorted && camera_model != CameraModelType::EQUIRECTANGULAR) {
                const bool rows = shutter_motion->readout_rows;
                const int full_extent = static_cast<int>(rows ? full_image_height : full_image_width);
                const int offset = rows ? tile_y_offset : tile_x_offset;
                const int extent = static_cast<int>(rows ? image_height : image_width);
                // gsplat's relative readout time divides by extent - 1.
                if (extent > 1) {
                    const auto pose_ver = viewpoint_camera.pose_version();
                    auto& cached = gsplat_thread_caches.shutter_poses[viewpoint_camera.uid()];
                    const bool hit =
                        cached.pose_version == pose_ver &&
                        cached.full_extent == full_extent &&
                        cached.offset == offset &&
                        cached.extent == extent &&
                        cached.motion.readout_rows == shutter_motion->readout_rows &&
                        cached.motion.rotation == shutter_motion->rotation &&
                        cached.motion.displacement == shutter_motion->displacement;
                    if (!hit) {
                        auto R_host = viewpoint_camera.R().cpu().contiguous();
                        auto T_host = viewpoint_camera.T().cpu().contiguous();
                        std::array<float, 9> rotation{};
                        std::array<float, 3> translation{};
                        std::memcpy(rotation.data(), R_host.ptr<float>(), sizeof(rotation));
                        std::memcpy(translation.data(), T_host.ptr<float>(), sizeof(translation));
                        const auto poses = rolling_shutter_window_poses(
                            *shutter_motion, rotation, translation, full_extent, offset, extent);
                        std::copy(poses.first.begin(), poses.first.end(), cached.packed.begin());
                        std::copy(poses.last.begin(), poses.last.end(), cached.packed.begin() + 16);
                        cached.pose_version = pose_ver;
                        cached.full_extent = full_extent;
                        cached.offset = offset;
                        cached.extent = extent;
                        cached.motion = *shutter_motion;
                    }
                    gsplat_thread_caches.staging.copy_to(
                        gsplat_thread_caches.shutter_viewmats, cached.packed.data(), cached.packed.size(), fwd_stream);
                    shutter_viewmats = gsplat_thread_caches.shutter_viewmats;
                    shutter_viewmats_ptr = shutter_viewmats.ptr<float>();
                    shutter_type = rows ? ShutterType::ROLLING_TOP_TO_BOTTOM : ShutterType::ROLLING_LEFT_TO_RIGHT;
                }
            }

            UnscentedTransformParameters ut_params;

            // Calculate buffer dimensions
            const uint32_t N = static_cast<uint32_t>(means.shape()[0]);
            const uint32_t C = 1;                                   // Single camera
            const uint32_t K = (sh_degree + 1u) * (sh_degree + 1u); // active SH coefficients including sh0
            const uint32_t H = image_height;
            const uint32_t W = image_width;
            const uint32_t num_tiles_y = (H + tile_size - 1) / tile_size;
            const uint32_t num_tiles_x = (W + tile_size - 1) / tile_size;

            // Determine channels based on render mode
            uint32_t channels = 3;
            if (render_mode == GsplatRenderMode::D || render_mode == GsplatRenderMode::ED) {
                channels = 1;
            } else if (render_mode == GsplatRenderMode::RGB_D || render_mode == GsplatRenderMode::RGB_ED) {
                channels = 4;
            } else if (render_mode == GsplatRenderMode::RGB_D_N) {
                channels = 8;
            } else if (render_mode == GsplatRenderMode::BAND) {
                channels = 6;
            }

            // Median depth needs the splat depth channel and the whole image.
            core::Tensor median_depth_tensor;
            core::Tensor median_ids_tensor;
            core::Tensor median_deltas_tensor;
            float* median_depth =
                (median_depth_in != nullptr && channels != 3 && tile_width == 0 && tile_height == 0)
                    ? median_depth_in
                    : nullptr;
            if (median_depth == nullptr && render_mode == GsplatRenderMode::RGB_D_N &&
                tile_width == 0 && tile_height == 0) {
                auto& cached_median = gsplat_thread_caches.median_depth_chw;
                const core::TensorShape median_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_median.is_valid() || cached_median.shape() != median_shape) {
                    cached_median = core::Tensor::empty(median_shape, core::Device::CUDA, core::DataType::Float32);
                }
                if (cached_median.stream() != fwd_stream) {
                    cached_median.set_stream(fwd_stream);
                }
                median_depth_tensor = cached_median;
                median_depth = cached_median.ptr<float>();
            }
            int32_t* median_ids_ptr = nullptr;
            float* median_deltas_ptr = nullptr;
            if (median_depth != nullptr) {
                auto& cached_ids = gsplat_thread_caches.median_ids_hw;
                const core::TensorShape ids_shape = {static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_ids.is_valid() || cached_ids.shape() != ids_shape) {
                    cached_ids = core::Tensor::empty(ids_shape, core::Device::CUDA, core::DataType::Int32);
                }
                if (cached_ids.stream() != fwd_stream) {
                    cached_ids.set_stream(fwd_stream);
                }
                median_ids_tensor = cached_ids;
                median_ids_ptr = cached_ids.ptr<int32_t>();

                auto& cached_deltas = gsplat_thread_caches.median_deltas_hw;
                if (!cached_deltas.is_valid() || cached_deltas.shape() != ids_shape) {
                    cached_deltas = core::Tensor::empty(ids_shape, core::Device::CUDA, core::DataType::Float32);
                }
                if (cached_deltas.stream() != fwd_stream) {
                    cached_deltas.set_stream(fwd_stream);
                }
                median_deltas_tensor = cached_deltas;
                median_deltas_ptr = cached_deltas.ptr<float>();
            }

            // Weighted pixels decide which sub-tiles get pairs; only whole-frame renders.
            core::Tensor tile_sub_masks;
            if (pixel_weights.is_valid() && tile_width == 0 && tile_height == 0 &&
                pixel_weights.dtype() == core::DataType::Float32 && pixel_weights.is_contiguous() &&
                pixel_weights.device() == core::Device::CUDA && pixel_weights.numel() == size_t{H} * W) {
                auto& cached = gsplat_thread_caches.tile_sub_masks;
                const core::TensorShape shape{num_tiles_y, num_tiles_x};
                if (!cached.is_valid() || cached.shape() != shape)
                    cached = core::Tensor::empty(shape, core::Device::CUDA, core::DataType::Int32);
                tile_sub_masks = cached;
                tile_sub_masks.set_stream(fwd_stream);
                gsplat_lfs::launch_tile_sub_masks_from_pixels(
                    pixel_weights.ptr<float>(), W, H, tile_size, num_tiles_x, num_tiles_y,
                    reinterpret_cast<uint32_t*>(tile_sub_masks.ptr<int32_t>()), fwd_stream, cull_margin);
            }
            const auto* const tile_sub_masks_ptr =
                tile_sub_masks.is_valid() ? reinterpret_cast<const uint32_t*>(tile_sub_masks.ptr<int32_t>()) : nullptr;

            // Geometry has zero background; only RGB contributes background color.
            core::Tensor feature_bg;
            if (channels != 3) {
                auto& cached_bg = gsplat_thread_caches.geometry_bg;
                if (!cached_bg.is_valid() || cached_bg.numel() != channels)
                    cached_bg = core::Tensor::empty({channels}, core::Device::CUDA);
                feature_bg = cached_bg;
                feature_bg.set_stream(fwd_stream);
                feature_bg.zero_();
                if (channels > 1 && bg_color_ptr) {
                    LFS_CUDA_CHECK(cudaMemcpyAsync(feature_bg.ptr<float>(), bg_color_ptr, 3 * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                }
                bg_color_ptr = feature_bg.ptr<float>();
            }

            // Cache static camera-space unit rays per intrinsic configuration for non-pinhole/non-ortho cameras.
            core::Tensor cached_unit_rays_tensor;
            const float* cached_unit_rays_ptr = nullptr;
            if (dist_on_host && tile_width == 0 && tile_height == 0 &&
                camera_model != CameraModelType::PINHOLE && camera_model != CameraModelType::ORTHO) {
                const UnitRayCacheKey ray_key{
                    .camera_model = static_cast<int>(camera_model),
                    .width = W,
                    .height = H,
                    .fx = k00,
                    .fy = k11,
                    .cx = k02,
                    .cy = k12,
                    .radial = radial_host,
                    .aux = aux_host,
                };
                auto& cache = gsplat_thread_caches.unit_rays_cache;
                const uint64_t tick = ++gsplat_thread_caches.unit_rays_clock;
                UnitRayCacheEntry* hit = nullptr;
                for (auto& entry : cache) {
                    if (entry.key == ray_key && entry.rays.is_valid()) {
                        hit = &entry;
                        break;
                    }
                }
                if (hit != nullptr) {
                    hit->last_used = tick;
                    cached_unit_rays_tensor = hit->rays;
                    cached_unit_rays_tensor.sync_to_stream(fwd_stream);
                } else {
                    const core::TensorShape ray_shape{H, W, 3UL};
                    auto rays_buf = core::Tensor::empty(ray_shape, core::Device::CUDA);
                    rays_buf.set_stream(fwd_stream);
                    gsplat_lfs::geometry_camera_rays(
                        rays_buf.ptr<float>(), W, H, K_ptr, camera_model,
                        radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream);
                    constexpr size_t kMaxUnitRayCacheEntries = 16;
                    if (cache.size() < kMaxUnitRayCacheEntries) {
                        cache.push_back(UnitRayCacheEntry{ray_key, rays_buf, tick});
                    } else {
                        auto lru = std::min_element(cache.begin(), cache.end(),
                                                    [](const UnitRayCacheEntry& a, const UnitRayCacheEntry& b) {
                                                        return a.last_used < b.last_used;
                                                    });
                        *lru = UnitRayCacheEntry{ray_key, rays_buf, tick};
                    }
                    cached_unit_rays_tensor = std::move(rays_buf);
                }
                cached_unit_rays_ptr = cached_unit_rays_tensor.ptr<float>();
            }

            // Calculate total memory needed (with alignment)
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };
            auto align256 = [](size_t size) {
                return (size + 255u) & ~size_t{255};
            };

            auto phase_arena = std::make_shared<RasterizerPhaseArena>(
                arena.get_allocator(frame_id, "gsplat.phase_arena"), fwd_stream,
                std::getenv("LFS_GSPLAT_PHASE_POISON") != nullptr);
            phase_arena->begin_phase(RasterizerPhaseArena::Phase::Forward, 0);
            auto make_fwd_oom_error = [](const size_t bytes) {
                return lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory while rendering during training.",
                    .detail = std::format("gsplat forward arena allocation failed ({} bytes)", bytes),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            auto phase_alloc_fwd = [&phase_arena, &make_fwd_oom_error](const size_t bytes) -> char* {
                if (bytes == 0)
                    return nullptr;
                char* ptr = nullptr;
                try {
                    ptr = phase_arena->allocator(RasterizerPhaseArena::Phase::Forward)(bytes);
                } catch (const std::runtime_error&) {
                    throw make_fwd_oom_error(bytes);
                }
                if (!ptr)
                    throw make_fwd_oom_error(bytes);
                return ptr;
            };

            uint32_t nnz = 0;
            uint32_t buf_n = N;
            int32_t* vis_gids_ptr_out = nullptr;
            if (C == 1 && N > 0) {
                vis_gids_ptr_out = reinterpret_cast<int32_t*>(
                    phase_alloc_fwd(static_cast<size_t>(N) * sizeof(int32_t)));
                auto* vis_mask_ptr = reinterpret_cast<uint8_t*>(
                    phase_alloc_fwd(static_cast<size_t>(N) * sizeof(uint8_t)));
                auto* d_nnz_ptr = reinterpret_cast<uint32_t*>(
                    phase_alloc_fwd(sizeof(uint32_t)));
                const size_t cub_ws_bytes = gsplat_lfs::query_vis_select_workspace_bytes(N, fwd_stream);
                void* cub_ws_ptr = phase_alloc_fwd(std::max<size_t>(cub_ws_bytes, size_t{1}));

                gsplat_lfs::projection_ut_3dgs_cull_and_select(
                    means_ptr, quats_ptr, scales_ptr, opacities_ptr,
                    shutter_viewmats_ptr ? shutter_viewmats_ptr : viewmat_ptr,
                    shutter_viewmats_ptr ? shutter_viewmats_ptr + 16 : nullptr,
                    K_ptr, N, image_width, image_height,
                    eps2d, near_plane, far_plane, radius_clip, calc_compensations,
                    camera_model, ut_params, shutter_type,
                    radial_ptr, tangential_ptr, thin_prism_ptr,
                    vis_mask_ptr, vis_gids_ptr_out, d_nnz_ptr,
                    cub_ws_ptr, cub_ws_bytes, fwd_stream);

                if (!gsplat_thread_caches.h_nnz_pinned) {
                    LFS_CUDA_CHECK(cudaMallocHost(&gsplat_thread_caches.h_nnz_pinned, sizeof(uint32_t)));
                }
                LFS_CUDA_CHECK_MSG(
                    cudaMemcpyAsync(gsplat_thread_caches.h_nnz_pinned, d_nnz_ptr, sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, fwd_stream),
                    "gsplat forward vis count D2H");
                LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(fwd_stream), "gsplat forward vis count sync");
                nnz = *gsplat_thread_caches.h_nnz_pinned;
                LFS_ASSERT(nnz <= N);

                buf_n = std::max<uint32_t>(nnz, 1u);
                phase_arena->rewind(align256(static_cast<size_t>(buf_n) * sizeof(int32_t)));
            }

            // Buffer sizes in bytes (compacted to surviving per-view splats when C == 1)
            const size_t radii_size = align(static_cast<size_t>(C) * buf_n * 2 * sizeof(int32_t));
            const size_t means2d_size = align(static_cast<size_t>(C) * buf_n * 2 * sizeof(float));
            const size_t depths_size = align(static_cast<size_t>(C) * buf_n * sizeof(float));
            const bool need_dirs = (sh_degree > 0 || sb_active);
            const size_t dirs_size = need_dirs ? align(static_cast<size_t>(C) * buf_n * 3 * sizeof(float)) : 0;
            const size_t conics_size = align(static_cast<size_t>(C) * buf_n * 3 * sizeof(float));
            // The mip filter writes the compensations and, after them, the dilations.
            const size_t compensations_size = calc_compensations ? align(2 * static_cast<size_t>(C) * buf_n * sizeof(float)) : 0;
            const size_t tiles_per_gauss_size = align(static_cast<size_t>(C) * buf_n * sizeof(int32_t));
            const size_t tile_offsets_size =
                align((C * num_tiles_y * num_tiles_x + 1u) * sizeof(int32_t));
            const size_t colors_size = align(static_cast<size_t>(C) * buf_n * channels * sizeof(float));
            const size_t last_ids_size = align(C * H * W * sizeof(int32_t));

            const size_t total_size = radii_size + means2d_size + depths_size + dirs_size +
                                      conics_size + compensations_size + tiles_per_gauss_size +
                                      tile_offsets_size + colors_size + last_ids_size;

            // Allocate compacted per-view buffers from phase_arena and retain prefix alongside vis_gids.
            char* blob = phase_alloc_fwd(total_size);

            // Carve out buffers (aligned)
            char* ptr = blob;
            auto* radii_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += radii_size;
            auto* means2d_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += means2d_size;
            auto* depths_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += depths_size;
            auto* dirs_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += dirs_size;
            auto* conics_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += conics_size;
            float* compensations_ptr_out = nullptr;
            float* dilations_ptr_out = nullptr;
            if (calc_compensations) {
                compensations_ptr_out = reinterpret_cast<float*>(ptr);
                dilations_ptr_out = compensations_ptr_out + static_cast<size_t>(C) * buf_n;
                ptr += compensations_size;
            }
            auto* tiles_per_gauss_ptr = reinterpret_cast<int32_t*>(ptr);
            ptr += tiles_per_gauss_size;
            auto* tile_offsets_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += tile_offsets_size;
            auto* colors_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += colors_size;
            auto* last_ids_ptr_out = reinterpret_cast<int32_t*>(ptr);

            phase_arena->retain_current();

            auto& cached_image_chw = gsplat_thread_caches.image_chw;
            auto& cached_alpha_chw = gsplat_thread_caches.alpha_chw;
            auto& cached_depth_chw = gsplat_thread_caches.depth_chw;
            const core::TensorShape image_shape = {
                static_cast<size_t>(channels), static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_image_chw.is_valid() || cached_image_chw.shape() != image_shape) {
                cached_image_chw = core::Tensor::empty(image_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_image_chw.stream() != fwd_stream) {
                cached_image_chw.set_stream(fwd_stream);
            }
            const core::TensorShape alpha_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_alpha_chw.is_valid() || cached_alpha_chw.shape() != alpha_shape) {
                cached_alpha_chw = core::Tensor::empty(alpha_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_alpha_chw.stream() != fwd_stream) {
                cached_alpha_chw.set_stream(fwd_stream);
            }
            float* const render_colors_ptr_out = cached_image_chw.ptr<float>();
            float* const render_alphas_ptr_out = cached_alpha_chw.ptr<float>();

            // Setup result struct
            gsplat_lfs::RasterizeWithSHResult result{
                .render_colors = render_colors_ptr_out,
                .render_alphas = render_alphas_ptr_out,
                .radii = radii_ptr_out,
                .means2d = means2d_ptr_out,
                .depths = depths_ptr_out,
                .colors = colors_ptr_out,
                .dirs = need_dirs ? dirs_ptr_out : nullptr,
                .conics = conics_ptr_out,
                .tiles_per_gauss = tiles_per_gauss_ptr,
                .tile_offsets = tile_offsets_ptr_out,
                .last_ids = last_ids_ptr_out,
                .compensations = compensations_ptr_out,
                .dilations = dilations_ptr_out,
                .isect_ids = nullptr,
                .flatten_ids = nullptr,
                .n_isects = 0};

            gsplat_lfs::IntersectArenaHooks arena_hooks{
                .allocate = [phase_arena, make_fwd_oom_error](const size_t bytes) -> char* {
                    if (bytes == 0)
                        return nullptr;
                    char* ptr = nullptr;
                    try {
                        ptr = phase_arena->allocator(RasterizerPhaseArena::Phase::Forward)(bytes);
                    } catch (const std::runtime_error&) {
                        throw make_fwd_oom_error(bytes);
                    }
                    if (!ptr)
                        throw make_fwd_oom_error(bytes);
                    return ptr;
                },
                .mark = [phase_arena]() { return phase_arena->mark(); },
                .rewind = [phase_arena](const size_t m) { phase_arena->rewind(m); },
                .retain_current = [phase_arena]() { phase_arena->retain_current(); },
                .reserve = [phase_arena, make_fwd_oom_error](const size_t bytes) {
                    bool ok = false;
                    try {
                        ok = phase_arena->ensure_capacity(bytes);
                    } catch (const std::runtime_error&) {
                        throw make_fwd_oom_error(bytes);
                    }
                    if (!ok)
                        throw make_fwd_oom_error(bytes);
                },
                .retain_outputs = true,
            };

            // Call raw pointer forward API
            gsplat_lfs::rasterize_from_world_with_sh_fwd(
                means_ptr,
                quats_ptr,
                scales_ptr,
                opacities_ptr,
                sh0_ptr,
                shN_source,
                sh_degree,
                sh_layout_degree,
                bg_color_ptr,
                bg_image_ptr, // per-pixel background image
                nullptr,      // masks
                N,
                C,
                K,
                image_width,
                image_height,
                tile_size,
                shutter_viewmats_ptr ? shutter_viewmats_ptr : viewmat_ptr,
                shutter_viewmats_ptr ? shutter_viewmats_ptr + 16 : nullptr,
                K_ptr,
                camera_model,
                eps2d,
                near_plane,
                far_plane,
                radius_clip,
                scaling_modifier,
                calc_compensations,
                static_cast<int>(render_mode),
                ut_params,
                shutter_type,
                radial_ptr,
                tangential_ptr,
                thin_prism_ptr,
                result,
                fwd_stream,
                viewmat_ptr,
                median_depth,
                tile_sub_masks_ptr,
                cached_unit_rays_ptr,
                median_ids_ptr,
                sb_active ? sb_params.ptr<float>() : nullptr,
                sb_lobes,
                median_deltas_ptr,
                &arena_hooks,
                vis_gids_ptr_out,
                nnz);
            // isect_ids / flatten_ids live in the frame's phase_arena prefix and
            // are released when arena.end_frame(...) finishes the frame.

            RenderOutput render_output;
            render_output.alpha = cached_alpha_chw;
            if (median_depth_tensor.is_valid()) {
                render_output.median_depth = median_depth_tensor;
            }

            switch (render_mode) {
            case GsplatRenderMode::RGB:
                render_output.image = cached_image_chw;
                break;
            case GsplatRenderMode::D:
                render_output.depth = cached_image_chw;
                break;
            case GsplatRenderMode::ED: {
                const core::TensorShape depth_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_depth_chw.is_valid() || cached_depth_chw.shape() != depth_shape ||
                    cached_depth_chw.stream() != fwd_stream) {
                    cached_depth_chw = core::Tensor::empty(depth_shape, core::Device::CUDA, core::DataType::Float32);
                    if (cached_depth_chw.stream() != fwd_stream)
                        cached_depth_chw.set_stream(fwd_stream);
                }
                render_output.depth = cached_image_chw.div(cached_alpha_chw.clamp_min(1e-10f));
                break;
            }
            case GsplatRenderMode::RGB_D_N:
                render_output.normal = cached_image_chw.slice(0, 4, 7);
                render_output.depth_sq = cached_image_chw.slice(0, 7, 8);
                [[fallthrough]];
            case GsplatRenderMode::RGB_D:
                render_output.image = cached_image_chw.slice(0, 0, 3);
                render_output.depth = cached_image_chw.slice(0, 3, 4);
                break;
            case GsplatRenderMode::BAND:
                render_output.image = cached_image_chw.slice(0, 0, 3);
                break;
            case GsplatRenderMode::RGB_ED: {
                render_output.image = cached_image_chw.slice(0, 0, 3);
                auto accum_depth = cached_image_chw.slice(0, 3, 4);
                render_output.depth = accum_depth.div(cached_alpha_chw.clamp_min(1e-10f));
                break;
            }
            }

            // NOTE: Background image blending is now handled inside gsplat kernel directly
            // No post-blending needed - bg_image participates in compositing

            render_output.width = static_cast<int>(image_width);
            render_output.height = static_cast<int>(image_height);

            // Build context for backward - store raw pointers
            GsplatRasterizeContext ctx;
            if (cached_unit_rays_tensor.is_valid()) {
                ctx.camera_rays = cached_unit_rays_tensor;
                ctx.unit_rays_ptr = cached_unit_rays_ptr;
            } else if (channels == 8) {
                auto& rays = gsplat_thread_caches.camera_rays;
                const core::TensorShape shape{H, W, 3UL};
                if (!rays.is_valid() || rays.shape() != shape)
                    rays = core::Tensor::empty(shape, core::Device::CUDA);
                ctx.camera_rays = rays;
                ctx.camera_rays.set_stream(fwd_stream);
                gsplat_lfs::geometry_camera_rays(ctx.camera_rays.ptr<float>(), W, H, K_ptr,
                                                 camera_model, radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream);
                if (camera_model != CameraModelType::PINHOLE && camera_model != CameraModelType::ORTHO) {
                    ctx.unit_rays_ptr = ctx.camera_rays.ptr<float>();
                }
            }

            // Store raw pointers directly (arena memory stays valid until end_frame)
            ctx.render_colors_ptr = render_colors_ptr_out;
            ctx.render_alphas_ptr = render_alphas_ptr_out;
            ctx.radii_ptr = radii_ptr_out;
            ctx.means2d_ptr = means2d_ptr_out;
            ctx.depths_ptr = depths_ptr_out;
            ctx.colors_ptr = colors_ptr_out;
            ctx.dirs_ptr = need_dirs ? dirs_ptr_out : nullptr;
            ctx.tile_offsets_ptr = tile_offsets_ptr_out;
            ctx.last_ids_ptr = last_ids_ptr_out;
            ctx.compensations_ptr = compensations_ptr_out;
            ctx.dilations_ptr = dilations_ptr_out;

            // Phase-arena retained prefix pointers (valid through backward; released on end_frame)
            ctx.isect_ids_ptr = result.isect_ids;
            ctx.isect_keys32_ptr = result.isect_keys32;
            ctx.sub_tile_masks = result.sub_tile_masks;
            ctx.flatten_ids_ptr = result.flatten_ids;
            ctx.n_isects = result.n_isects;
            ctx.batches = std::move(result.batches);
            ctx.tiles_per_gauss_ptr = tiles_per_gauss_ptr;
            ctx.conics_ptr = conics_ptr_out;
            ctx.n_sort = result.n_sort;
            ctx.tile_order_ptr = result.tile_order;

            // Save input tensors for backward (these are references, not copies)
            ctx.means = means;
            ctx.quats = quats;
            ctx.scales = scales;
            ctx.opacities = opacities;
            ctx.sh0 = sh0;
            ctx.shN = shN;
            ctx.sb_params = sb_params;

            // Store camera pointers
            ctx.viewmat_ptr = viewmat_ptr;
            ctx.cam_position_ptr = viewpoint_camera.cam_position_ptr();
            ctx.K_ptr = K_ptr;
            ctx.K_tensor = K_tensor;
            ctx.shutter_viewmats_ptr = shutter_viewmats_ptr;
            ctx.shutter_type = shutter_type;
            ctx.shutter_viewmats = shutter_viewmats;
            ctx.bg_color = channels == 3 ? bg_color : feature_bg;
            ctx.bg_image = bg_image; // Save bg_image for backward pass

            // Distortion coefficients
            ctx.radial_ptr = radial_ptr;
            ctx.tangential_ptr = tangential_ptr;
            ctx.thin_prism_ptr = thin_prism_ptr;
            ctx.radial_cuda = radial_cuda;
            ctx.tangential_cuda = tangential_cuda;
            ctx.thin_prism_cuda = thin_prism_cuda;

            // Save settings
            ctx.N = N;
            ctx.nnz = nnz;
            ctx.vis_gids_ptr = vis_gids_ptr_out;
            ctx.K_sh = K;
            ctx.channels = channels;
            ctx.sh_degree = sh_degree;
            ctx.sh_layout_degree = sh_layout_degree;
            ctx.sb_lobes = sb_lobes;
            ctx.sb_active = sb_active;
            ctx.image_width = image_width;
            ctx.image_height = image_height;
            ctx.tile_size = tile_size;
            ctx.tile_width = num_tiles_x;
            ctx.tile_height = num_tiles_y;
            ctx.eps2d = eps2d;
            ctx.near_plane = near_plane;
            ctx.far_plane = far_plane;
            ctx.radius_clip = radius_clip;
            ctx.scaling_modifier = scaling_modifier;
            ctx.calc_compensations = calc_compensations;
            ctx.render_mode = render_mode;
            ctx.camera_model = camera_model;
            ctx.frame_id = frame_id;
            ctx.phase_arena = std::move(phase_arena);
            ctx.stream = fwd_stream;
            ctx.render_tile_x_offset = tile_x_offset;
            ctx.render_tile_y_offset = tile_y_offset;
            ctx.render_tile_width = tile_width;
            ctx.render_tile_height = tile_height;
            ctx.tile_sub_masks = tile_sub_masks;
            ctx.median_ids_ptr = median_ids_ptr;
            ctx.median_ids = std::move(median_ids_tensor);
            ctx.median_deltas_ptr = median_deltas_ptr;
            ctx.median_deltas = std::move(median_deltas_tensor);

            return std::pair{render_output, ctx};
        } catch (const lfs::Exception& exception) {
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            auto error = exception.error();
            lfs::SmallFields fields;
            fields.add("camera", viewpoint_camera.image_name());
            throw lfs::Exception(std::move(error).with_context(
                "gsplat_rasterize_forward", LFS_SOURCE_SITE_CURRENT(), std::move(fields)));
        } catch (...) {
            // Only unwind the arena (which also owns retained isect buffers).
            // End on the same stream begin_frame used (same guard → same value),
            // not the streamless device-sync path, so the arena frame chain stays
            // intact for the next frame instead of falling back to a full sync.
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            throw;
        }
    }

    std::function<char*(size_t)> begin_gsplat_loss_phase(GsplatRasterizeContext& ctx) {
        if (!ctx.phase_arena) {
            auto& arena = core::GlobalArenaManager::instance().get_arena();
            ctx.phase_arena = std::make_shared<RasterizerPhaseArena>(
                arena.get_allocator(ctx.frame_id, "gsplat.loss_backward"), ctx.stream);
        }
        ctx.phase_arena->begin_phase(RasterizerPhaseArena::Phase::Loss, 0);
        return ctx.phase_arena->allocator(RasterizerPhaseArena::Phase::Loss);
    }

    size_t gsplat_loss_phase_available_bytes(const GsplatRasterizeContext& ctx) {
        return ctx.phase_arena ? ctx.phase_arena->available_phase_bytes() : 0;
    }

    void gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const core::Tensor& grad_image,
        const core::Tensor& grad_alpha,
        core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const core::Tensor& pixel_error_map,
        const core::Tensor& edge_weight_map,
        core::Tensor edge_score_out,
        const core::Tensor& grad_depth,
        const core::Tensor& grad_normal,
        float flatten_weight,
        const GsplatColorVarianceLoss& color_variance,
        core::Tensor blend_peak_out,
        const core::Tensor& grad_depth_sq,
        int fuse_shN_iteration,
        const core::Tensor& grad_median_depth,
        const core::Tensor& free_space_limit,
        const core::Tensor& free_space_weight) {

        // Get arena for temporary allocations
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        // Run the backward work + arena frame release on the exact stream the
        // forward began the frame on (ctx.stream), so begin_frame and end_frame
        // chain on the same stream rather than relying on the caller's guard
        // matching. Falls back to the current/tensor stream only if unset.
        const cudaStream_t stream = ctx.stream
                                        ? ctx.stream
                                        : (core::getCurrentCUDAStream()
                                               ? core::getCurrentCUDAStream()
                                               : ctx.means.stream());
        try {
            auto arena_allocator = arena.get_allocator(ctx.frame_id, "gsplat.backward");
            if (ctx.phase_arena) {
                ctx.phase_arena->begin_phase(RasterizerPhaseArena::Phase::Backward, 0);
                arena_allocator = ctx.phase_arena->allocator(RasterizerPhaseArena::Phase::Backward);
            }
            // A caller may produce loss gradients on a different stream from
            // the saved forward context. Order every raw-pointer read explicitly.
            for (const auto* gradient :
                 {&grad_image, &grad_alpha, &grad_depth, &grad_normal, &grad_depth_sq,
                  &grad_median_depth, &free_space_limit, &free_space_weight}) {
                if (gradient->is_valid() && gradient->numel() > 0) {
                    gradient->sync_to_stream(stream);
                }
            }

            const uint32_t N = ctx.N;
            const uint32_t H = ctx.image_height;
            const uint32_t W = ctx.image_width;
            const uint32_t channels = ctx.channels;

            // Pixel-error densification input ([H, W] or [1, H, W])
            const auto densification_rows = gaussian_model.densification_rows(N);
            const bool update_densification_info = densification_rows.error != nullptr;
            core::Tensor error_map_2d;
            if (update_densification_info && pixel_error_map.is_valid() && pixel_error_map.numel() > 0) {
                error_map_2d = pixel_error_map;
                if (error_map_2d.ndim() == 3 && error_map_2d.shape()[0] == 1) {
                    error_map_2d = error_map_2d.squeeze(0);
                }
                assert(error_map_2d.ndim() == 2 &&
                       static_cast<uint32_t>(error_map_2d.shape()[0]) == H &&
                       static_cast<uint32_t>(error_map_2d.shape()[1]) == W &&
                       "pixel_error_map must have shape [H, W] or [1, H, W]");
                if (error_map_2d.device() != core::Device::CUDA) {
                    error_map_2d = error_map_2d.cuda();
                }
                if (!error_map_2d.is_contiguous()) {
                    error_map_2d = error_map_2d.contiguous();
                }
            }
            const float* const pixel_error_map_ptr = (update_densification_info && error_map_2d.is_valid())
                                                         ? error_map_2d.ptr<float>()
                                                         : nullptr;
            // Calculate sizes for arena allocation
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            const bool have_color_grad = channels == 3 && grad_image.is_valid() && grad_image.numel() > 0;
            const bool expected_depth = ctx.render_mode == GsplatRenderMode::ED || ctx.render_mode == GsplatRenderMode::RGB_ED;
            const bool use_grad_planes = (channels != 3 && !expected_depth);
            const bool have_alpha_grad = !expected_depth && grad_alpha.is_valid() && grad_alpha.numel() > 0;
            size_t v_render_colors_size = (have_color_grad || use_grad_planes) ? 0 : align(H * W * channels * sizeof(float));
            size_t v_render_alphas_size = have_alpha_grad ? 0 : align(H * W * sizeof(float));
            // Gaussian gradients add straight into the optimizer's gradients.
            // Means are staged only when the densification norm needs this
            // frame's gradient alone.
            const bool stage_means = densification_rows.weight != nullptr && pixel_error_map_ptr == nullptr;
            size_t v_means_size = stage_means ? align(N * 3 * sizeof(float)) : 0;

            size_t total_bwd_size = v_render_colors_size + v_render_alphas_size + v_means_size;

            // The trainer can reuse the loss phase's memory for the temporary RGB/geometry gradients.
            const uint32_t bwd_color_n = ctx.vis_gids_ptr ? std::max<uint32_t>(ctx.nnz, 1u) : N;
            const size_t color_grad_bytes = ctx.phase_arena ? static_cast<size_t>(bwd_color_n) * channels * sizeof(float) : 0;
            const size_t bwd_bytes = total_bwd_size + color_grad_bytes;
            char* bwd_blob = bwd_bytes > 0 ? arena_allocator(bwd_bytes) : nullptr;
            if (bwd_bytes > 0 && bwd_blob == nullptr) {
                throw lfs::Exception(lfs::make_error(lfs::ErrorInit{
                    .code = lfs::ErrorCode::ResourceExhausted,
                    .domain = lfs::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory during training backward.",
                    .detail = std::format("gsplat backward arena allocation failed ({} bytes)", bwd_bytes),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Carve out backward buffers
            char* bwd_ptr = bwd_blob;
            float* v_render_colors_ptr = nullptr;
            float* v_render_alphas_ptr = nullptr;
            if (have_color_grad) {
                v_render_colors_ptr = const_cast<float*>(grad_image.ptr<float>());
            } else if (!use_grad_planes) {
                v_render_colors_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_colors_size;
            }
            if (!have_alpha_grad) {
                v_render_alphas_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_alphas_size;
            } else {
                v_render_alphas_ptr = const_cast<float*>(grad_alpha.ptr<float>());
            }
            auto& means_grad = optimizer.get_grad(ParamType::Means);
            auto& rotation_grad = optimizer.get_grad(ParamType::Rotation);
            auto& scaling_grad = optimizer.get_grad(ParamType::Scaling);
            auto& opacity_grad = optimizer.get_grad(ParamType::Opacity);
            for (auto* grad : {&means_grad, &rotation_grad, &scaling_grad, &opacity_grad}) {
                grad->set_stream(stream);
            }
            float* const v_means_ptr = stage_means ? reinterpret_cast<float*>(bwd_ptr) : means_grad.ptr<float>();
            float* const v_quats_ptr = rotation_grad.ptr<float>();
            float* const v_scales_ptr = scaling_grad.ptr<float>();
            float* const v_opacities_ptr = opacity_grad.ptr<float>(); // [N, 1] is [N] in memory

            if (total_bwd_size > 0) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(bwd_blob, 0, total_bwd_size, stream),
                    "gsplat backward gradient arena clear");
            }

            gsplat_lfs::RenderGradPlanes grad_planes{};
            if (channels != 3) {
                if (use_grad_planes) {
                    auto bind_grad = [&](const core::Tensor& grad, int count) -> const float* {
                        if (!grad.is_valid() || grad.numel() == 0)
                            return nullptr;
                        LFS_ASSERT_MSG(grad.numel() == static_cast<size_t>(count) * H * W && grad.is_contiguous(),
                                       "GUT geometry gradient shape mismatch");
                        core::pin_operands({&grad});
                        return grad.ptr<float>();
                    };
                    if (channels > 1)
                        grad_planes.v_rgb = bind_grad(grad_image, 3);
                    grad_planes.v_depth = bind_grad(grad_depth, 1);
                    if (channels == 8) {
                        grad_planes.v_normal = bind_grad(grad_normal, 3);
                        grad_planes.v_depth_sq = bind_grad(grad_depth_sq, 1);
                    }
                } else {
                    const size_t plane_bytes = static_cast<size_t>(H) * W * sizeof(float);
                    auto copy_grad = [&](const core::Tensor& grad, int offset, int count) {
                        if (!grad.is_valid() || grad.numel() == 0)
                            return;
                        LFS_ASSERT_MSG(grad.numel() == static_cast<size_t>(count) * H * W && grad.is_contiguous(), "GUT geometry gradient shape mismatch");
                        core::pin_operands({&grad});
                        LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_colors_ptr + static_cast<size_t>(offset) * H * W,
                                                       grad.ptr<float>(), count * plane_bytes, cudaMemcpyDeviceToDevice, stream));
                    };
                    if (channels > 1)
                        copy_grad(grad_image, 0, 3);
                    copy_grad(grad_depth, channels == 1 ? 0 : 3, 1);
                    if (channels == 8) {
                        copy_grad(grad_normal, 4, 3);
                        copy_grad(grad_depth_sq, 7, 1);
                    }
                    if (expected_depth) {
                        if (grad_alpha.is_valid() && grad_alpha.numel()) {
                            core::pin_operands({&grad_alpha});
                            LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_alphas_ptr, grad_alpha.ptr<float>(), plane_bytes, cudaMemcpyDeviceToDevice, stream));
                        }
                        const size_t depth_offset = channels == 1 ? 0 : 3ULL * H * W;
                        gsplat_lfs::expected_depth_bwd(ctx.render_colors_ptr + depth_offset, ctx.render_alphas_ptr,
                                                       v_render_colors_ptr + depth_offset, v_render_alphas_ptr, H * W, stream);
                    }
                }
            }
            UnscentedTransformParameters ut_params;

            // Get background color and image pointers (same as forward)
            const bool use_bg_image = ctx.bg_image.is_valid() && !ctx.bg_image.is_empty();
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image
                bg_image_ptr = ctx.bg_image.ptr<float>();
            } else if (ctx.bg_color.is_valid() && ctx.bg_color.numel() > 0) {
                bg_color_ptr = ctx.bg_color.ptr<float>();
            }

            const bool edge_scoring =
                edge_weight_map.is_valid() && edge_score_out.is_valid() &&
                edge_weight_map.device() == core::Device::CUDA &&
                edge_score_out.device() == core::Device::CUDA &&
                (edge_weight_map.dtype() == core::DataType::Float32 ||
                 edge_weight_map.dtype() == core::DataType::Float16) &&
                edge_score_out.dtype() == core::DataType::Float32 &&
                edge_weight_map.ndim() == 2 && edge_score_out.ndim() == 1 &&
                edge_weight_map.shape()[0] == static_cast<size_t>(H) &&
                edge_weight_map.shape()[1] == static_cast<size_t>(W) &&
                edge_score_out.numel() == static_cast<size_t>(N);
            const void* const edge_weight_map_ptr =
                edge_scoring ? edge_weight_map.data_ptr() : nullptr;
            const bool edge_weight_fp16 =
                edge_scoring && edge_weight_map.dtype() == core::DataType::Float16;
            float* const edge_score_out_ptr =
                edge_scoring ? edge_score_out.ptr<float>() : nullptr;

            gsplat_lfs::ColorVarianceRender gsplat_color_variance;
            core::Tensor color_variance_pixel_weight_sum;
            if (!std::isfinite(color_variance.weight) || color_variance.weight < 0.0f) {
                throw std::runtime_error("Color variance weight must be finite and nonnegative");
            }
            if (color_variance.weight > 0.0f && channels >= 3 && ctx.render_colors_ptr != nullptr) {
                auto loss = color_variance.loss;
                if (loss.is_valid() && (loss.numel() != 1 || loss.device() != core::Device::CUDA ||
                                        loss.dtype() != core::DataType::Float32 || !loss.is_contiguous())) {
                    throw std::runtime_error("Color variance loss must be a CUDA Float32 scalar");
                }
                const auto& pixel_weight = color_variance.pixel_weight;
                const bool has_pixel_weight = pixel_weight.is_valid() && pixel_weight.numel() > 0;
                if (has_pixel_weight) {
                    if (pixel_weight.shape() != core::TensorShape{static_cast<size_t>(H), static_cast<size_t>(W)} ||
                        pixel_weight.device() != core::Device::CUDA || !pixel_weight.is_contiguous() ||
                        pixel_weight.dtype() != core::DataType::Float32) {
                        throw std::runtime_error("Color variance pixel weights must be contiguous CUDA Float32 [H, W]");
                    }
                    core::CUDAStreamGuard sum_guard(stream);
                    pixel_weight.sync_to_stream(stream);
                    color_variance_pixel_weight_sum = pixel_weight.sum();
                    color_variance_pixel_weight_sum.sync_to_stream(stream);
                }
                core::pin_operands({&loss, &pixel_weight, &color_variance_pixel_weight_sum});
                if (loss.is_valid()) {
                    loss.sync_to_stream(stream);
                }
                gsplat_color_variance.render_colors = ctx.render_colors_ptr;
                if (has_pixel_weight) {
                    gsplat_color_variance.pixel_weight = pixel_weight.ptr<float>();
                    gsplat_color_variance.pixel_weight_sum = color_variance_pixel_weight_sum.ptr<float>();
                }
                gsplat_color_variance.loss_out = loss.is_valid() ? loss.ptr<float>() : nullptr;
                gsplat_color_variance.weight = color_variance.weight;
            }

            // The SH/SB backward adds straight into the optimizer's gradients unless fused.
            const bool fuse_sh0 = fuse_shN_iteration >= 0 &&
                                  optimizer.can_fuse_gut_sh0(fuse_shN_iteration);
            float* dst_sh0 = nullptr;
            if (!fuse_sh0) {
                auto& sh0_grad = optimizer.get_grad(ParamType::Sh0);
                if (sh0_grad.is_valid() && sh0_grad.numel() > 0) {
                    sh0_grad.set_stream(stream);
                    dst_sh0 = sh0_grad.ptr<float>();
                }
            }
            const bool fuse_shN = fuse_shN_iteration >= 0 && ctx.sh_degree > 0 &&
                                  optimizer.can_fuse_gut_shN(fuse_shN_iteration);
            float* dst_shN = nullptr;
            if (ctx.sh_degree > 0 && !fuse_shN) {
                auto& shN_grad = optimizer.get_grad(ParamType::ShN);
                if (shN_grad.is_valid() && shN_grad.numel() > 0) {
                    shN_grad.set_stream(stream);
                    dst_shN = shN_grad.ptr<float>();
                }
            }
            const bool sb_eval_active = ctx.sb_active && ctx.sb_lobes > 0 &&
                                        ctx.sb_params.is_valid() && ctx.sb_params.numel() > 0;
            const bool fuse_sb = sb_eval_active && fuse_shN_iteration >= 0 &&
                                 optimizer.can_fuse_gut_sb(fuse_shN_iteration);
            const float* sb_params_ptr = nullptr;
            float* dst_sb_params = nullptr;
            if (sb_eval_active && !fuse_sb) {
                auto& sb_grad = optimizer.get_grad(ParamType::SbParams);
                if (sb_grad.is_valid() && sb_grad.numel() > 0) {
                    sb_grad.set_stream(stream);
                    sb_params_ptr = ctx.sb_params.ptr<float>();
                    dst_sb_params = sb_grad.ptr<float>();
                }
            }

            if (blend_peak_out.is_valid()) {
                blend_peak_out.sync_to_stream(stream);
                blend_peak_out.set_stream(stream);
            }
            const float* const blend_peak_ptr =
                blend_peak_out.is_valid() ? blend_peak_out.ptr<float>() : nullptr;
            std::function<void(const float*, const float*, uint32_t, const int32_t*, cudaStream_t)> on_sh_colors_ready;
            if (fuse_sh0 || fuse_sb || fuse_shN) {
                on_sh_colors_ready = [&, fuse_sh0, fuse_sb, fuse_shN, blend_peak_ptr](
                                         const float* v_colors_ptr, const float* dirs_ptr,
                                         const uint32_t color_stride, const int32_t* gid_to_vis,
                                         const cudaStream_t exec_stream) {
                    if (fuse_sh0) {
                        if (!optimizer.step_gut_fused_sh0(
                                fuse_shN_iteration, v_colors_ptr,
                                static_cast<int>(color_stride), blend_peak_ptr, exec_stream, gid_to_vis)) {
                            throw std::runtime_error("gsplat_rasterize_backward: fused sh0 step failed after can_fuse_gut_sh0 succeeded");
                        }
                    }
                    if (fuse_sb) {
                        if (!optimizer.step_gut_fused_sb(
                                fuse_shN_iteration, v_colors_ptr, dirs_ptr, v_means_ptr,
                                static_cast<int>(color_stride), blend_peak_ptr, exec_stream, gid_to_vis)) {
                            throw std::runtime_error("gsplat_rasterize_backward: fused sb step failed after can_fuse_gut_sb succeeded");
                        }
                    }
                    if (fuse_shN) {
                        if (!optimizer.step_gut_fused_shN(
                                fuse_shN_iteration, v_colors_ptr, dirs_ptr,
                                static_cast<int>(color_stride), exec_stream, gid_to_vis)) {
                            throw std::runtime_error("gsplat_rasterize_backward: fused shN step failed after can_fuse_gut_shN succeeded");
                        }
                    }
                };
            }
            gsplat_lfs::ExtraDepthBwd extra_depth{};
            if (channels == 4 || channels == 8) {
                if (ctx.median_ids_ptr != nullptr && grad_median_depth.is_valid() && grad_median_depth.numel() > 0) {
                    LFS_ASSERT_MSG(grad_median_depth.numel() == static_cast<size_t>(H) * W &&
                                       grad_median_depth.is_contiguous() &&
                                       grad_median_depth.device() == core::Device::CUDA &&
                                       grad_median_depth.dtype() == core::DataType::Float32,
                                   "GUT median depth gradient shape/type mismatch");
                    core::pin_operands({&grad_median_depth});
                    extra_depth.v_median_depth = grad_median_depth.ptr<float>();
                    extra_depth.median_ids = ctx.median_ids_ptr;
                    extra_depth.median_deltas = ctx.median_deltas_ptr;
                }
                if (free_space_limit.is_valid() && free_space_limit.numel() > 0 &&
                    free_space_weight.is_valid() && free_space_weight.numel() > 0) {
                    LFS_ASSERT_MSG(free_space_limit.numel() == static_cast<size_t>(H) * W &&
                                       free_space_weight.numel() == static_cast<size_t>(H) * W &&
                                       free_space_limit.is_contiguous() && free_space_weight.is_contiguous() &&
                                       free_space_limit.device() == core::Device::CUDA &&
                                       free_space_weight.device() == core::Device::CUDA,
                                   "GUT free-space buffer shape/device mismatch");
                    core::pin_operands({&free_space_limit, &free_space_weight});
                    extra_depth.free_space_limit = free_space_limit.ptr<float>();
                    extra_depth.free_space_weight = free_space_weight.ptr<float>();
                }
            }

            std::optional<gsplat_lfs::IntersectArenaHooks> bwd_arena_hooks;
            if (ctx.phase_arena && (!ctx.batches.empty() || (ctx.vis_gids_ptr != nullptr && static_cast<bool>(on_sh_colors_ready)))) {
                auto make_bwd_oom_error = [](const size_t bytes) {
                    return lfs::Exception(lfs::make_error(lfs::ErrorInit{
                        .code = lfs::ErrorCode::ResourceExhausted,
                        .domain = lfs::ErrorDomain::CUDA,
                        .user_message = "Ran out of GPU memory during training backward.",
                        .detail = std::format("gsplat backward arena allocation failed ({} bytes)", bytes),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                };
                bwd_arena_hooks = gsplat_lfs::IntersectArenaHooks{
                    .allocate = [phase_arena = ctx.phase_arena, make_bwd_oom_error](const size_t bytes) -> char* {
                        if (bytes == 0)
                            return nullptr;
                        char* ptr = nullptr;
                        try {
                            ptr = phase_arena->allocator(RasterizerPhaseArena::Phase::Backward)(bytes);
                        } catch (const std::runtime_error&) {
                            throw make_bwd_oom_error(bytes);
                        }
                        if (!ptr)
                            throw make_bwd_oom_error(bytes);
                        return ptr;
                    },
                    .mark = [phase_arena = ctx.phase_arena]() { return phase_arena->mark(); },
                    .rewind = [phase_arena = ctx.phase_arena](const size_t m) { phase_arena->rewind(m); },
                    .retain_current = {},
                    .reserve = [phase_arena = ctx.phase_arena, make_bwd_oom_error](const size_t bytes) {
                        bool ok = false;
                        try {
                            ok = phase_arena->ensure_capacity(bytes);
                        } catch (const std::runtime_error&) {
                            throw make_bwd_oom_error(bytes);
                        }
                        if (!ok)
                            throw make_bwd_oom_error(bytes);
                    },
                    .retain_outputs = false,
                };
            }

            // Call backward with raw pointers
            gsplat_lfs::rasterize_from_world_with_sh_bwd(
                ctx.means.ptr<float>(),
                ctx.quats.ptr<float>(),
                ctx.scales.ptr<float>(),
                ctx.opacities.ptr<float>(),
                ctx.sh_degree,
                ctx.sh_layout_degree,
                bg_color_ptr,
                bg_image_ptr, // per-pixel background image
                nullptr,      // masks
                N,
                1, // C
                ctx.image_width,
                ctx.image_height,
                ctx.tile_size,
                ctx.shutter_viewmats_ptr ? ctx.shutter_viewmats_ptr : ctx.viewmat_ptr,
                ctx.shutter_viewmats_ptr ? ctx.shutter_viewmats_ptr + 16 : nullptr,
                ctx.K_ptr,
                ctx.camera_model,
                ctx.eps2d,
                ctx.near_plane,
                ctx.far_plane,
                ctx.radius_clip,
                ctx.scaling_modifier,
                ctx.calc_compensations,
                static_cast<int>(ctx.render_mode),
                ut_params,
                ctx.shutter_type,
                ctx.radial_ptr,
                ctx.tangential_ptr,
                ctx.thin_prism_ptr,
                ctx.render_alphas_ptr,
                ctx.last_ids_ptr,
                ctx.tile_offsets_ptr,
                ctx.flatten_ids_ptr,
                // Batched contexts have no retained list; backward replays each leaf.
                static_cast<uint32_t>(ctx.n_sort),
                ctx.colors_ptr,
                ctx.dirs_ptr,
                ctx.radii_ptr,
                ctx.means2d_ptr,
                ctx.depths_ptr,
                ctx.compensations_ptr,
                ctx.dilations_ptr,
                v_render_colors_ptr,
                v_render_alphas_ptr,
                v_means_ptr,
                v_quats_ptr,
                v_scales_ptr,
                v_opacities_ptr,
                dst_sh0,
                dst_shN,
                densification_rows.weight,
                densification_rows.error,
                pixel_error_map_ptr,
                edge_weight_map_ptr,
                edge_score_out_ptr,
                stream, ctx.batches, ctx.tiles_per_gauss_ptr, ctx.viewmat_ptr,
                ctx.conics_ptr, ctx.sub_tile_masks ? ctx.isect_ids_ptr : nullptr,
                ctx.tile_sub_masks.is_valid()
                    ? reinterpret_cast<const uint32_t*>(ctx.tile_sub_masks.ptr<int32_t>())
                    : nullptr,
                gsplat_color_variance,
                blend_peak_out.is_valid() ? blend_peak_out.ptr<float>() : nullptr,
                color_grad_bytes > 0 ? reinterpret_cast<float*>(bwd_blob + total_bwd_size) : nullptr,
                ctx.unit_rays_ptr,
                grad_planes,
                on_sh_colors_ready,
                ctx.sub_tile_masks ? ctx.isect_keys32_ptr : nullptr,
                edge_weight_fp16,
                ctx.tile_order_ptr,
                extra_depth,
                sb_params_ptr,
                ctx.sb_active ? ctx.sb_lobes : 0u,
                dst_sb_params,
                bwd_arena_hooks ? &*bwd_arena_hooks : nullptr,
                ctx.vis_gids_ptr,
                ctx.nnz);

            gsplat_lfs::flatten_scale_grad(ctx.scales.ptr<float>(), v_scales_ptr, N, flatten_weight, stream);
            optimizer.set_ray_depth_view(ctx.cam_position_ptr, ctx.far_plane);

            if (densification_rows.weight != nullptr && (pixel_error_map_ptr != nullptr || stage_means)) {
                gaussian_model._densification_info.set_stream(stream);
            }
            if (stage_means) {
                kernels::launch_grad_accumulate(means_grad.ptr<float>(), v_means_ptr, N * 3, stream);
                kernels::launch_grad_norm_accumulate(
                    densification_rows.weight,
                    v_means_ptr,
                    N,
                    stream);
            }

            // Projection is shared by all tile batches. Publish only after the
            // complete backward succeeds, while its full-frame radii are alive.
            // Inference and strategies that do not request this metric do no work.
            auto& shares = gaussian_model._max_screen_share;
            if (optimizer.collect_projected_screen_share() &&
                shares.is_valid() && shares.numel() == N && N > 0) {
                shares.sync_to_stream(stream);
                const uint32_t share_n = ctx.vis_gids_ptr ? ctx.nnz : N;
                if (share_n > 0) {
                    kernels::launch_accumulate_projected_screen_share(
                        ctx.radii_ptr, ctx.means2d_ptr, shares.ptr<float>(), share_n, W, H, stream, ctx.vis_gids_ptr);
                }
                shares.set_stream(stream);
            }

            // Isect/flatten ids stay in the TLS VMM cache for the next forward.
            // Arena still ends with the frame.
            arena.end_frame(ctx.frame_id, stream);
        } catch (...) {
            arena.end_frame(ctx.frame_id, stream);
            throw;
        }
    }

    bool release_gsplat_rasterizer_thread_local_caches() noexcept {
        gsplat_thread_caches.staging.release();
        if (gsplat_thread_caches.h_nnz_pinned) {
            (void)cudaFreeHost(gsplat_thread_caches.h_nnz_pinned);
            gsplat_thread_caches.h_nnz_pinned = nullptr;
        }
        gsplat_thread_caches.K = {};
        gsplat_thread_caches.radial = {};
        gsplat_thread_caches.tangential = {};
        gsplat_thread_caches.thin_prism = {};
        gsplat_thread_caches.shutter_viewmats = {};
        gsplat_thread_caches.image_chw = {};
        gsplat_thread_caches.alpha_chw = {};
        gsplat_thread_caches.depth_chw = {};
        gsplat_thread_caches.median_depth_chw = {};
        gsplat_thread_caches.median_ids_hw = {};
        gsplat_thread_caches.median_deltas_hw = {};
        gsplat_thread_caches.camera_rays = {};
        gsplat_thread_caches.geometry_bg = {};
        gsplat_thread_caches.tile_sub_masks = {};
        gsplat_thread_caches.unit_rays_cache.clear();
        gsplat_thread_caches.shutter_poses.clear();
        return !gsplat_thread_caches.K.is_valid() &&
               !gsplat_thread_caches.image_chw.is_valid() &&
               !gsplat_thread_caches.alpha_chw.is_valid() &&
               !gsplat_thread_caches.depth_chw.is_valid() &&
               !gsplat_thread_caches.tile_sub_masks.is_valid();
    }

    namespace {
        // main-thread TLS gsplat caches released before pool shutdown.
        const bool g_gsplat_tls_release_hook_registered = [] {
            lfs::core::register_gpu_pre_shutdown_hook([]() noexcept {
                (void)release_gsplat_rasterizer_thread_local_caches();
                (void)gsplat_lfs::release_intersect_thread_local_cache();
            });
            return true;
        }();
    } // namespace

} // namespace lfs::training
