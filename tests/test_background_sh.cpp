/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "training/components/background_sh.hpp"
#include "training/kernels/background_sh.hpp"
#include "training/kernels/background_sh_math.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <glm/glm.hpp>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <sstream>
#include <vector>

namespace {

    using lfs::core::Camera;
    using lfs::core::CameraModelType;
    using lfs::core::DataType;
    using lfs::core::Device;
    using lfs::core::Tensor;
    using lfs::training::BackgroundSH;
    using lfs::training::BackgroundSHConfig;
    using lfs::training::BackgroundSHMask;
    using lfs::training::ParallaxViewInput;
    namespace sky = lfs::training::background_sh;

    constexpr int kW = 32;
    constexpr int kH = 24;
    constexpr double kPi = 3.14159265358979323846;

    std::unique_ptr<Camera> make_camera(const std::array<float, 9>& r, const int w = kW, const int h = kH,
                                        const CameraModelType model = CameraModelType::PINHOLE) {
        auto rot = Tensor::from_vector(std::vector<float>(r.begin(), r.end()), {3, 3}, Device::CPU);
        auto t = Tensor::from_vector(std::vector<float>{0.3f, -0.2f, 1.1f}, {3}, Device::CPU);
        return std::make_unique<Camera>(rot, t, 24.0f, 22.0f, w * 0.5f, h * 0.5f, Tensor{}, Tensor{},
                                        model, "sky", std::filesystem::path{}, std::filesystem::path{}, w, h, 0);
    }

    std::array<float, 9> test_rot() {
        const float cy = std::cos(0.6f), sy = std::sin(0.6f), cp = std::cos(-0.35f), sp = std::sin(-0.35f);
        return {cy, 0.0f, sy, sp * sy, cp, -sp * cy, -cp * sy, sp, cp * cy};
    }

    std::vector<glm::dvec3> host_directions(const Camera& cam) {
        const auto w2c = cam.world_view_transform().cpu().to_vector();
        const auto [fx, fy, cx, cy] = cam.get_intrinsics();
        const int w = cam.image_width(), h = cam.image_height();
        std::vector<glm::dvec3> dirs(static_cast<size_t>(w * h));
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < w; ++x) {
                double cdir[3], wdir[3];
                sky::camera_ray<double>(static_cast<int>(cam.camera_model_type()), x, y, w, h, fx, fy, cx, cy, cdir);
                sky::world_direction<double>(w2c.data(), cdir, wdir);
                dirs[static_cast<size_t>(y * w + x)] = glm::normalize(glm::dvec3(wdir[0], wdir[1], wdir[2]));
            }
        return dirs;
    }

    std::vector<double> host_raw(const std::vector<glm::dvec3>& dirs, const std::vector<double>& coeffs) {
        const size_t n = dirs.size();
        std::vector<double> raw(3 * n);
        double b[sky::kMaxCoeffs];
        for (size_t p = 0; p < n; ++p) {
            sky::eval_basis<3, double>(dirs[p].x, dirs[p].y, dirs[p].z, b);
            for (int c = 0; c < 3; ++c) {
                double v = sky::kColorOffset;
                for (int k = 0; k < sky::kMaxCoeffs; ++k)
                    v += coeffs[3 * k + c] * b[k];
                raw[c * n + p] = v;
            }
        }
        return raw;
    }

    std::array<double, 9> look_at_w2c(const glm::dvec3& eye, const glm::dvec3& target) {
        const glm::dvec3 f = glm::normalize(target - eye);
        const glm::dvec3 r = glm::normalize(glm::cross(f, glm::dvec3(0.0, -1.0, 0.0)));
        const glm::dvec3 d = glm::cross(f, r);
        return {r.x, r.y, r.z, d.x, d.y, d.z, f.x, f.y, f.z};
    }

    std::vector<ParallaxViewInput> make_outdoor_views(const int n_views, const int w, const int h) {
        std::vector<ParallaxViewInput> views;
        views.reserve(static_cast<size_t>(n_views));
        const double fx = 0.75 * w, fy = 0.75 * w, cx = 0.5 * w, cy = 0.5 * h;
        for (int i = 0; i < n_views; ++i) {
            const double ang = 2.0 * kPi * i / n_views;
            const glm::dvec3 eye(10.0 * std::cos(ang), -1.0, 10.0 * std::sin(ang));
            const glm::dvec3 target(eye.x - std::cos(ang + 0.35), eye.y + 0.05, eye.z - std::sin(ang + 0.35));
            const auto R = look_at_w2c(eye, target);
            ParallaxViewInput v{.rotation_w2c = R,
                                .cam_center = {eye.x, eye.y, eye.z},
                                .fx = fx,
                                .fy = fy,
                                .cx = cx,
                                .cy = cy,
                                .model = sky::kModelPinhole,
                                .width = w,
                                .height = h,
                                .rgb_hwc = std::vector<float>(static_cast<size_t>(w * h * 3))};
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    double cd[3];
                    sky::camera_ray<double>(sky::kModelPinhole, x, y, w, h, fx, fy, cx, cy, cd);
                    const glm::dvec3 d = glm::normalize(glm::dvec3(
                        R[0] * cd[0] + R[3] * cd[1] + R[6] * cd[2],
                        R[1] * cd[0] + R[4] * cd[1] + R[7] * cd[2],
                        R[2] * cd[0] + R[5] * cd[1] + R[8] * cd[2]));
                    const double el = std::clamp(-d.y, 0.0, 1.0);
                    const double tex = 0.07 * (((x ^ y) & 1) ? 1.0 : -1.0);
                    const glm::dvec3 rgb =
                        (-d.y > 0.08) ? glm::dvec3(0.84 - 0.22 * el + 0.04 * d.x, 0.86 - 0.08 * el, 0.90 + 0.06 * el)
                                      : glm::dvec3(0.20 + tex, 0.24 + tex, 0.18 + tex);
                    const size_t base = static_cast<size_t>(y * w + x) * 3;
                    for (int c = 0; c < 3; ++c)
                        v.rgb_hwc[base + c] = static_cast<float>(std::clamp(rgb[c], 0.0, 1.0));
                }
            views.push_back(std::move(v));
        }
        return views;
    }

    double min_raw_4pi(const std::vector<float>& coeffs) {
        double basis[sky::kMaxCoeffs]{};
        double mn = std::numeric_limits<double>::infinity();
        for (int ie = 0; ie < 24; ++ie) {
            const double se = -1.0 + 2.0 * (ie + 0.5) / 24.0;
            const double ce = std::sqrt(std::max(0.0, 1.0 - se * se));
            for (int ia = 0; ia < 48; ++ia) {
                const double phi = 2.0 * kPi * (ia + 0.5) / 48.0;
                sky::eval_basis<3, double>(ce * std::cos(phi), -se, ce * std::sin(phi), basis);
                for (int c = 0; c < 3; ++c) {
                    double v = sky::kColorOffset;
                    for (int k = 0; k < sky::kMaxCoeffs; ++k)
                        v += coeffs[3 * k + c] * basis[k];
                    mn = std::min(mn, v);
                }
            }
        }
        return mn;
    }

} // namespace

TEST(BackgroundShTest, ForwardBackwardMatchCentralDifferencesMaskAndUpwardRecovery) {
    const auto cam = make_camera(test_rot());
    const auto dirs = host_directions(*cam);
    const size_t n = dirs.size();

    std::vector<double> coeffs(48, 0.0);
    for (size_t i = 0; i < 48; ++i)
        coeffs[i] = 0.08 * std::sin(static_cast<double>(i) * 1.3 + 0.4);
    coeffs[0] = 0.6;
    coeffs[1] = -0.5;
    coeffs[2] = -1.85; // straddles ReLU clamp

    BackgroundSH sky_bg(3);
    sky_bg.set_coefficient_values(std::vector<float>(coeffs.begin(), coeffs.end()));

    // Forward matches host reference + masked kept pixels show kept_background.
    Tensor out;
    std::vector<float> mask_v(n, 0.0f);
    for (size_t p = 0; p < n; ++p)
        mask_v[p] = (p % 3 == 0) ? 1.0f : 0.0f;
    const Tensor kept_bg = Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, 0.123f, Device::CUDA);
    const BackgroundSHMask mask{.mask = Tensor::from_vector(mask_v, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                                .segment_and_ignore = true};
    sky_bg.render(*cam, out, &mask, kept_bg);
    const auto rendered = out.to_vector();
    const auto raw = host_raw(dirs, coeffs);
    for (size_t p = 0; p < n; ++p) {
        for (int c = 0; c < 3; ++c) {
            const double expected = mask_v[p] > 0.5f ? 0.123 : std::max(raw[c * n + p], 0.0);
            EXPECT_NEAR(rendered[c * n + p], expected, 1e-5);
        }
    }

    // Backward matches float64 central differences (keeping clamped pixels non-negative g so FD is smooth).
    std::vector<double> g(3 * n), alpha(n);
    for (size_t p = 0; p < n; ++p) {
        alpha[p] = (p % 5) * 0.2;
        bool near_zero = false;
        for (int c = 0; c < 3; ++c) {
            double gv = 0.5 * std::cos(static_cast<double>(c * n + p) * 0.37);
            if (raw[c * n + p] <= 0.0)
                gv = std::abs(gv);
            if (std::abs(raw[c * n + p]) < 2e-3)
                near_zero = true;
            g[c * n + p] = gv;
        }
        if (near_zero)
            alpha[p] = 1.0;
    }
    const auto eval_loss = [&](const std::vector<double>& cvec) {
        const auto r = host_raw(dirs, cvec);
        double loss = 0.0;
        for (size_t p = 0; p < n; ++p)
            for (int c = 0; c < 3; ++c)
                loss += g[c * n + p] * (1.0 - alpha[p]) * (1.0 - mask_v[p]) * std::max(r[c * n + p], 0.0);
        return loss;
    };
    sky_bg.zero_grad();
    sky_bg.backward(*cam,
                    Tensor::from_vector(std::vector<float>(g.begin(), g.end()),
                                        {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                    Tensor::from_vector(std::vector<float>(alpha.begin(), alpha.end()),
                                        {1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA),
                    &mask);
    const auto grad = sky_bg.grad().to_vector();
    constexpr double eps = 1e-5;
    for (size_t i = 0; i < 48; ++i) {
        auto plus = coeffs, minus = coeffs;
        plus[i] += eps;
        minus[i] -= eps;
        const double fd = (eval_loss(plus) - eval_loss(minus)) / (2.0 * eps);
        EXPECT_NEAR(grad[i], fd, 1e-4 * std::abs(fd) + 1e-4) << "coeff=" << i;
    }

    // One-sided upward recovery unblocks negative lobes when open, but stays bitwise 0 when closed-black.
    const float dark_dc = static_cast<float>((-0.05 - 0.5) / 0.28209479177387814);
    std::vector<float> dark(48, 0.0f);
    dark[0] = dark[1] = dark[2] = dark_dc;
    BackgroundSH open_dark(3);
    open_dark.set_coefficient_values(dark); // c_init is zero -> NOT closed_black
    ASSERT_FALSE(open_dark.is_closed_black());
    const Tensor neg_g = Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -1.0f, Device::CUDA);
    const Tensor zero_a = Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    open_dark.backward(*cam, neg_g, zero_a);
    EXPECT_LT(open_dark.grad().to_vector()[0], -10.0f);

    BackgroundSH locked_dark(3);
    locked_dark.set_coefficient_values(dark);
    locked_dark.set_prior_anchor(dark, {0.0f, -1.0f, 0.0f});
    ASSERT_TRUE(locked_dark.is_closed_black());
    locked_dark.backward(*cam, neg_g, zero_a);
    for (const float gv : locked_dark.grad().to_vector())
        EXPECT_EQ(gv, 0.0f);
}

TEST(BackgroundShTest, AdamRegularizersKeepFull4PiPositiveWithoutBlackSeams) {
    BackgroundSH sky_bg(3);
    std::vector<float> bad(48, 0.0f);
    bad[0] = bad[1] = bad[2] = 0.5f;
    bad[9] = -1.8f; // drives negative lobe on part of the sphere
    sky_bg.set_coefficient_values(bad);
    ASSERT_LT(min_raw_4pi(sky_bg.coefficient_values()), -0.2);

    for (int s = 0; s < 800; ++s) {
        sky_bg.zero_grad();
        sky_bg.step();
    }
    EXPECT_GT(min_raw_4pi(sky_bg.coefficient_values()), 0.0);
}

TEST(BackgroundShTest, SerializeRoundTripsAndRejectsMalformedData) {
    BackgroundSH sky_bg(3, {.cubemap_res = 4});
    std::vector<float> c(48, 0.0f);
    for (size_t i = 0; i < 48; ++i)
        c[i] = 0.05f * static_cast<float>(static_cast<int>(i % 7) - 3);
    sky_bg.set_coefficient_values(c);
    sky_bg.set_prior_anchor(c, {0.2f, -0.95f, 0.24f});
    std::vector<float> cube(6 * 4 * 4 * 3, 0.0f);
    for (size_t i = 0; i < cube.size(); ++i)
        cube[i] = 0.02f * std::sin(static_cast<float>(i) * 0.31f);
    sky_bg.set_cubemap_residual_values(cube);
    sky_bg.step();

    std::ostringstream out(std::ios::binary);
    sky_bg.serialize(out);
    const std::string blob = out.str();

    std::istringstream in(blob, std::ios::binary);
    BackgroundSH restored(0, {.cubemap_res = 0});
    restored.adopt(BackgroundSH::deserialize(in));
    EXPECT_EQ(restored.degree(), 3);
    EXPECT_EQ(restored.step_count(), 1);
    EXPECT_EQ(restored.cubemap_res(), 4);
    EXPECT_EQ(restored.values().to_vector(), sky_bg.values().to_vector());
    EXPECT_EQ(restored.c_init().to_vector(), sky_bg.c_init().to_vector());
    EXPECT_EQ(restored.cubemap_values().to_vector(), sky_bg.cubemap_values().to_vector());
    EXPECT_EQ(restored.up_axis(), sky_bg.up_axis());

    // Bad version, degree > 3, and truncated streams throw.
    for (const std::pair<size_t, uint32_t>& corrupt : std::array<std::pair<size_t, uint32_t>, 2>{{{0, 99u}, {4, 4u}}}) {
        std::string bad = blob;
        std::memcpy(bad.data() + corrupt.first, &corrupt.second, sizeof(uint32_t));
        std::istringstream bad_in(bad, std::ios::binary);
        EXPECT_THROW((void)BackgroundSH::deserialize(bad_in), std::runtime_error);
    }
    std::istringstream trunc(blob.substr(0, blob.size() / 2), std::ios::binary);
    EXPECT_THROW((void)BackgroundSH::deserialize(trunc), std::runtime_error);
}

TEST(BackgroundShTest, ParallaxPriorFitsOutdoorSkyAndLocksClosedSceneBlack) {
    // Outdoor scene: recovers upper sky accurately and keeps full 4pi positive.
    const auto outdoor = make_outdoor_views(24, 48, 36);
    BackgroundSH sky_bg(3);
    const auto summary = sky_bg.fit_parallax_prior_from_views(outdoor);
    EXPECT_FALSE(summary.closed_scene);
    EXPECT_FALSE(sky_bg.is_closed_black());
    EXPECT_GT(summary.stage2_bins, 20);
    EXPECT_GT(min_raw_4pi(sky_bg.coefficient_values()), 0.0);

    // Closed textured box (no consistent infinity sky): locks pitch-black and remains invariant.
    auto closed = outdoor;
    for (size_t i = 0; i < closed.size(); ++i)
        for (size_t p = 0; p < closed[i].rgb_hwc.size(); p += 3) {
            const float pat = (((p / 3 + i * 7) & 1u) ? 0.35f : 0.15f);
            closed[i].rgb_hwc[p + 0] = pat;
            closed[i].rgb_hwc[p + 1] = pat;
            closed[i].rgb_hwc[p + 2] = pat;
        }
    BackgroundSH closed_sky(3);
    const auto closed_summary = closed_sky.fit_parallax_prior_from_views(closed);
    EXPECT_TRUE(closed_summary.closed_scene);
    EXPECT_TRUE(closed_sky.is_closed_black());
    const auto cam = make_camera(test_rot());
    Tensor rendered;
    closed_sky.render(*cam, rendered);
    for (const float px : rendered.to_vector())
        EXPECT_EQ(px, 0.0f);
    closed_sky.backward(*cam, Tensor::full({3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, -1.0f, Device::CUDA),
                        Tensor::zeros({1, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA));
    closed_sky.step();
    EXPECT_TRUE(closed_sky.is_closed_black());
}

TEST(BackgroundShTest, ParallaxPriorDiskLoaderMatchesInMemoryFit) {
    const auto views = make_outdoor_views(24, 48, 36);
    const auto tmp = std::filesystem::temp_directory_path() / "lfs_sky_prior_disk_test";
    std::filesystem::remove_all(tmp);
    std::filesystem::create_directories(tmp);

    std::vector<std::shared_ptr<Camera>> cams;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& v = views[i];
        const auto path = tmp / ("v_" + std::to_string(i) + ".png");
        std::vector<uint8_t> u8(v.rgb_hwc.size());
        for (size_t j = 0; j < v.rgb_hwc.size(); ++j)
            u8[j] = static_cast<uint8_t>(std::lround(std::clamp(v.rgb_hwc[j], 0.0f, 1.0f) * 255.0f));
        ASSERT_TRUE(lfs::core::save_png(path, u8.data(), v.width, v.height, 3, 8, 1));

        std::vector<float> rf(v.rotation_w2c.begin(), v.rotation_w2c.end());
        std::vector<float> tf(3);
        for (int r = 0; r < 3; ++r)
            tf[r] = -static_cast<float>(v.rotation_w2c[r * 3 + 0] * v.cam_center[0] +
                                        v.rotation_w2c[r * 3 + 1] * v.cam_center[1] +
                                        v.rotation_w2c[r * 3 + 2] * v.cam_center[2]);
        cams.push_back(std::make_shared<Camera>(
            Tensor::from_vector(rf, {3, 3}, Device::CPU), Tensor::from_vector(tf, {3}, Device::CPU),
            static_cast<float>(v.fx), static_cast<float>(v.fy), static_cast<float>(v.cx), static_cast<float>(v.cy),
            Tensor{}, Tensor{}, CameraModelType::PINHOLE, path.filename().string(), path, std::filesystem::path{},
            v.width, v.height, static_cast<int>(i)));
    }

    BackgroundSH disk_sky(3), mem_sky(3);
    const auto s_disk = disk_sky.fit_parallax_prior(cams);
    const auto s_mem = mem_sky.fit_parallax_prior_from_views(views);
    std::filesystem::remove_all(tmp);

    EXPECT_EQ(s_disk.closed_scene, s_mem.closed_scene);
    EXPECT_FALSE(s_disk.closed_scene);
    const auto c_disk = disk_sky.coefficient_values();
    const auto c_mem = mem_sky.coefficient_values();
    ASSERT_EQ(c_disk.size(), c_mem.size());
    for (size_t i = 0; i < c_disk.size(); ++i)
        EXPECT_NEAR(c_disk[i], c_mem[i], 2e-2f) << "coeff=" << i;
}

TEST(BackgroundShTest, UndistortedFisheyeRenderUsesPinholeProjection) {
    const auto rot = test_rot();
    const auto r_tensor = Tensor::from_vector(std::vector<float>(rot.begin(), rot.end()), {3, 3}, Device::CPU);
    const auto t_tensor = Tensor::from_vector(std::vector<float>{0.3f, -0.2f, 1.1f}, {3}, Device::CPU);
    const auto radial = Tensor::from_vector(std::vector<float>{-0.1f, 0.02f, 0.0f, 0.0f}, {4}, Device::CPU);

    Camera prepared(r_tensor, t_tensor, 24.0f, 22.0f, kW * 0.5f, kH * 0.5f, radial, Tensor{},
                    CameraModelType::FISHEYE, "fisheye_undist", std::filesystem::path{}, std::filesystem::path{},
                    kW, kH, 0);
    prepared.prepare_undistortion();
    ASSERT_TRUE(prepared.is_undistort_prepared());

    const auto [fx, fy, cx, cy] = prepared.get_intrinsics();
    Camera pinhole(r_tensor, t_tensor, fx, fy, cx, cy, Tensor{}, Tensor{},
                   CameraModelType::PINHOLE, "pinhole_ref", std::filesystem::path{}, std::filesystem::path{},
                   prepared.image_width(), prepared.image_height(), 1);

    BackgroundSH sky_bg(3);
    std::vector<float> coeffs(48, 0.0f);
    for (size_t i = 0; i < coeffs.size(); ++i)
        coeffs[i] = 0.08f * static_cast<float>(static_cast<int>(i % 5) - 2);
    sky_bg.set_coefficient_values(coeffs);

    Tensor out_prepared, out_pinhole;
    sky_bg.render(prepared, out_prepared);
    sky_bg.render(pinhole, out_pinhole);
    ASSERT_EQ(out_prepared.shape(), out_pinhole.shape());

    const auto a = out_prepared.cpu().to_vector();
    const auto b = out_pinhole.cpu().to_vector();
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i)
        EXPECT_NEAR(a[i], b[i], 1e-6f) << "idx=" << i;
}

TEST(BackgroundShTest, SegmentAndIgnoreBackwardLearnsSkyAndIgnoresZeroBand) {
    const auto cam = make_camera(test_rot());
    const auto dirs = host_directions(*cam);
    const size_t n = dirs.size();

    std::vector<double> coeffs(48, 0.0);
    for (size_t i = 0; i < 48; ++i)
        coeffs[i] = 0.06 * std::cos(static_cast<double>(i) * 1.1 + 0.2);
    coeffs[0] = 0.7;
    coeffs[1] = 0.4;
    coeffs[2] = 0.9;

    BackgroundSH sky_bg(3);
    sky_bg.set_coefficient_values(std::vector<float>(coeffs.begin(), coeffs.end()));
    const auto raw = host_raw(dirs, coeffs);

    std::vector<uint8_t> mask_u8(n, 0);
    std::vector<double> gt(3 * n, 0.0);
    std::vector<float> kept_bg_vec(3 * n, 0.0f);
    for (size_t p = 0; p < n; ++p) {
        const int band = static_cast<int>(p % 3);
        mask_u8[p] = (band == 0) ? 0 : ((band == 1) ? 128 : 255);
        for (int c = 0; c < 3; ++c) {
            const double pred = std::max(raw[c * n + p], 0.0);
            const double delta = ((p + static_cast<size_t>(c)) % 2 == 0) ? 0.18 : -0.02;
            gt[c * n + p] = std::clamp(pred + delta, 0.0, 1.0);
            kept_bg_vec[c * n + p] = 0.1f + 0.05f * static_cast<float>((p + static_cast<size_t>(c)) % 7);
        }
    }

    constexpr double kSkyPhotoWeight = 1.5;
    constexpr double kDelta = 0.05;
    auto huber_loss = [&](const double diff) {
        const double ad = std::abs(diff);
        return ad <= kDelta ? (0.5 * diff * diff / kDelta) : (ad - 0.5 * kDelta);
    };
    const auto eval_loss = [&](const std::vector<double>& cvec) {
        const auto r = host_raw(dirs, cvec);
        double loss = 0.0;
        const double sky_scale = kSkyPhotoWeight / (3.0 * static_cast<double>(n));
        for (size_t p = 0; p < n; ++p) {
            if (mask_u8[p] == 128) {
                for (int c = 0; c < 3; ++c)
                    loss += sky_scale * huber_loss(std::max(r[c * n + p], 0.0) - gt[c * n + p]);
            }
        }
        return loss;
    };

    const Tensor gt_t = Tensor::from_vector(
        std::vector<float>(gt.begin(), gt.end()), {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    const Tensor mask_t = Tensor::from_vector(
        std::vector<int>(mask_u8.begin(), mask_u8.end()),
        {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA)
                              .to(DataType::UInt8);

    // Forward render under SegmentAndIgnore: Keep (255) pixels receive kept_bg, Segment (128) pixels receive SH skybox.
    const Tensor kept_bg = Tensor::from_vector(
        kept_bg_vec, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    const BackgroundSHMask seg_ignore_mask{.mask = mask_t, .segment_and_ignore = true};
    Tensor rendered;
    sky_bg.render(*cam, rendered, &seg_ignore_mask, kept_bg);
    const auto rendered_vec = rendered.cpu().to_vector();
    for (size_t p = 0; p < n; ++p) {
        if (mask_u8[p] == 255) {
            for (size_t c = 0; c < 3; ++c)
                EXPECT_NEAR(rendered_vec[c * n + p], kept_bg_vec[c * n + p], 1e-6f);
        } else if (mask_u8[p] == 128) {
            for (size_t c = 0; c < 3; ++c)
                EXPECT_NEAR(rendered_vec[c * n + p], static_cast<float>(std::max(raw[c * n + p], 0.0)), 1e-5f);
        }
    }

    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, mask_t, static_cast<float>(kSkyPhotoWeight));
    const auto grad = sky_bg.grad().to_vector();

    constexpr double eps = 1e-5;
    for (size_t i = 0; i < 48; ++i) {
        auto plus = coeffs, minus = coeffs;
        plus[i] += eps;
        minus[i] -= eps;
        const double fd = (eval_loss(plus) - eval_loss(minus)) / (2.0 * eps);
        EXPECT_NEAR(grad[i], fd, 1e-4 * std::abs(fd) + 1e-4) << "coeff=" << i;
    }

    // Zero-band only: targets on ignore pixels must yield exact zero gradient.
    const Tensor all_zero_mask = Tensor::zeros({static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA, DataType::UInt8);
    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, all_zero_mask, static_cast<float>(kSkyPhotoWeight));
    for (const float gv : sky_bg.grad().to_vector())
        EXPECT_EQ(gv, 0.0f);

    // Keep-band only: foreground pixels must never push gradients into the skybox.
    const Tensor all_keep_mask = Tensor::full(
        {static_cast<size_t>(kH), static_cast<size_t>(kW)}, 255.0f, Device::CUDA, DataType::Float32)
                                     .to(DataType::UInt8);
    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, all_keep_mask, static_cast<float>(kSkyPhotoWeight));
    for (const float gv : sky_bg.grad().to_vector())
        EXPECT_EQ(gv, 0.0f);
}

TEST(BackgroundShTest, MaskPriorFitsSkyFromSegmentBandAndFallsBackOnClosedIndoor) {
    // Heavily occluded forest canopy where unmasked parallax fails, but mask==128 reveals true sky patches.
    auto views = make_outdoor_views(24, 48, 36);
    for (size_t i = 0; i < views.size(); ++i) {
        auto& v = views[i];
        v.mask_u8.assign(static_cast<size_t>(v.width * v.height), 255);
        for (int y = 0; y < v.height; ++y) {
            for (int x = 0; x < v.width; ++x) {
                const size_t px = static_cast<size_t>(y * v.width + x);
                if (x < 3 || y >= v.height - 3) {
                    v.mask_u8[px] = 0;
                    v.rgb_hwc[px * 3 + 0] = 0.0f;
                    v.rgb_hwc[px * 3 + 1] = 0.0f;
                    v.rgb_hwc[px * 3 + 2] = 0.0f;
                    continue;
                }
                double cd[3];
                sky::camera_ray<double>(sky::kModelPinhole, x, y, v.width, v.height, v.fx, v.fy, v.cx, v.cy, cd);
                const glm::dvec3 d = glm::normalize(glm::dvec3(
                    v.rotation_w2c[0] * cd[0] + v.rotation_w2c[3] * cd[1] + v.rotation_w2c[6] * cd[2],
                    v.rotation_w2c[1] * cd[0] + v.rotation_w2c[4] * cd[1] + v.rotation_w2c[7] * cd[2],
                    v.rotation_w2c[2] * cd[0] + v.rotation_w2c[5] * cd[1] + v.rotation_w2c[8] * cd[2]));
                if (-d.y > 0.12) {
                    if ((x + y) % 5 == 0) {
                        v.mask_u8[px] = 128;
                        v.rgb_hwc[px * 3 + 0] = 0.35f;
                        v.rgb_hwc[px * 3 + 1] = 0.72f;
                        v.rgb_hwc[px * 3 + 2] = 0.94f;
                    } else {
                        const float foliage = (((x ^ y) & 1) ? 0.28f : 0.10f);
                        v.rgb_hwc[px * 3 + 0] = foliage * 0.7f;
                        v.rgb_hwc[px * 3 + 1] = foliage;
                        v.rgb_hwc[px * 3 + 2] = foliage * 0.5f;
                    }
                }
            }
        }
    }

    // Without mask_u8, dense foliage defeats the unmasked parallax gate -> closed black.
    auto unmasked_views = views;
    for (auto& v : unmasked_views)
        v.mask_u8.clear();
    BackgroundSH unmasked_sky(3);
    EXPECT_TRUE(unmasked_sky.fit_parallax_prior_from_views(unmasked_views).closed_scene);

    // With mask_u8==128, the mask prior recovers the blue sky accurately and stays positive over 4pi.
    BackgroundSH masked_sky(3);
    const auto summary = masked_sky.fit_parallax_prior_from_views(views);
    EXPECT_FALSE(summary.closed_scene);
    EXPECT_FALSE(masked_sky.is_closed_black());
    EXPECT_GT(summary.stage2_bins, 4);
    EXPECT_GT(min_raw_4pi(masked_sky.coefficient_values()), 0.0);

    const auto cam = make_camera(test_rot());
    Tensor rendered;
    masked_sky.render(*cam, rendered);
    const auto px_out = rendered.cpu().to_vector();
    const size_t np = static_cast<size_t>(kW * kH);
    const auto dirs = host_directions(*cam);
    int checked = 0;
    for (size_t p = 0; p < np; ++p) {
        if (-dirs[p].y > 0.25) {
            EXPECT_NEAR(px_out[0 * np + p], 0.35f, 0.12f);
            EXPECT_NEAR(px_out[1 * np + p], 0.72f, 0.12f);
            EXPECT_NEAR(px_out[2 * np + p], 0.94f, 0.12f);
            ++checked;
        }
    }
    EXPECT_GT(checked, 0);

    // Indoor views with only {0, 255} masks and textured walls fall back to closed black.
    auto indoor = unmasked_views;
    for (size_t i = 0; i < indoor.size(); ++i) {
        indoor[i].mask_u8.assign(static_cast<size_t>(indoor[i].width * indoor[i].height), 255);
        for (size_t p = 0; p < indoor[i].rgb_hwc.size(); p += 3) {
            const float pat = (((p / 3 + i * 5) & 1u) ? 0.38f : 0.14f);
            indoor[i].rgb_hwc[p + 0] = pat;
            indoor[i].rgb_hwc[p + 1] = pat;
            indoor[i].rgb_hwc[p + 2] = pat;
            if ((p / 3) % 7 == 0)
                indoor[i].mask_u8[p / 3] = 0;
        }
    }
    BackgroundSH indoor_sky(3);
    const auto indoor_summary = indoor_sky.fit_parallax_prior_from_views(indoor);
    EXPECT_TRUE(indoor_summary.closed_scene);
    EXPECT_TRUE(indoor_sky.is_closed_black());
}

TEST(BackgroundShTest, CubemapForwardBackwardMatchCentralDifferencesAndZeroSkySkip) {
    constexpr int kRes = 4;
    const auto cam = make_camera(test_rot());
    const auto dirs = host_directions(*cam);
    const size_t n = dirs.size();

    BackgroundSH sky_bg(3, {.cubemap_res = kRes});
    std::vector<double> coeffs(48, 0.0);
    coeffs[0] = 0.2;
    coeffs[1] = 0.3;
    coeffs[2] = 0.4;
    sky_bg.set_coefficient_values(std::vector<float>(coeffs.begin(), coeffs.end()));

    std::vector<float> cube(6 * kRes * kRes * 3, 0.0f);
    for (size_t i = 0; i < cube.size(); ++i)
        cube[i] = 0.08f * std::sin(static_cast<float>(i) * 0.27f + 0.1f);
    sky_bg.set_cubemap_residual_values(cube);

    // Forward matches SH + bilinear cubemap evaluation.
    Tensor out;
    sky_bg.render(*cam, out);
    const auto rendered = out.cpu().to_vector();
    const auto sh_raw = host_raw(dirs, coeffs);
    for (size_t p = 0; p < n; ++p) {
        float delta[3]{};
        lfs::core::eval_skybox_cubemap_bilinear(
            cube.data(), kRes, static_cast<float>(dirs[p].x), static_cast<float>(dirs[p].y),
            static_cast<float>(dirs[p].z), delta);
        for (int c = 0; c < 3; ++c) {
            const float expected = std::max(static_cast<float>(sh_raw[c * n + p]) + delta[c], 0.0f);
            EXPECT_NEAR(rendered[c * n + p], expected, 1e-5f);
        }
    }

    // Cubemap backward matches central differences under SegmentAndIgnore.
    std::vector<float> mask_v(n, 0.5f);
    std::vector<float> gt(3 * n, 0.0f);
    for (size_t p = 0; p < n; ++p) {
        for (size_t c = 0; c < 3; ++c)
            gt[c * n + p] = std::clamp(rendered[c * n + p] + ((p + c) % 2 == 0 ? 0.12f : -0.09f), 0.0f, 1.0f);
    }
    const Tensor mask_t = Tensor::from_vector(mask_v, {static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    const Tensor gt_t = Tensor::from_vector(gt, {3, static_cast<size_t>(kH), static_cast<size_t>(kW)}, Device::CUDA);
    constexpr double kSkyPhotoWeight = 2.0;
    const auto eval_loss = [&](const std::vector<float>& cvec) {
        double loss = 0.0;
        const double sky_scale = kSkyPhotoWeight / (3.0 * static_cast<double>(n));
        for (size_t p = 0; p < n; ++p) {
            float delta[3]{};
            lfs::core::eval_skybox_cubemap_bilinear(
                cvec.data(), kRes, static_cast<float>(dirs[p].x), static_cast<float>(dirs[p].y),
                static_cast<float>(dirs[p].z), delta);
            for (size_t c = 0; c < 3; ++c) {
                const double pred = std::max(sh_raw[c * n + p] + static_cast<double>(delta[c]), 0.0);
                const double d = pred - static_cast<double>(gt[c * n + p]);
                const double ad = std::abs(d);
                const double huber = ad <= 0.05 ? (10.0 * d * d) : (ad - 0.025);
                loss += sky_scale * huber;
            }
        }
        return loss;
    };

    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, mask_t, static_cast<float>(kSkyPhotoWeight));
    const auto cube_grad = sky_bg.cubemap_grad().cpu().to_vector();
    double sum_abs_grad = 0.0;
    for (const float v : cube_grad)
        sum_abs_grad += std::abs(v);
    EXPECT_GT(sum_abs_grad, 1e-4);

    constexpr float eps = 5e-4f;
    for (size_t i = 0; i < cube.size(); i += 7) {
        auto plus = cube, minus = cube;
        plus[i] += eps;
        minus[i] -= eps;
        const double fd = (eval_loss(plus) - eval_loss(minus)) / (2.0 * static_cast<double>(eps));
        EXPECT_NEAR(cube_grad[i], static_cast<float>(fd), 2e-4f * std::abs(static_cast<float>(fd)) + 5e-5f)
            << "texel_elem=" << i;
    }

    // Zero-sky observation frame: backward_segment_and_ignore on Keep-only mask + step() leaves state intact.
    const auto sh_before = sky_bg.values().cpu().to_vector();
    const auto cube_before = sky_bg.cubemap_values().cpu().to_vector();
    const Tensor all_keep = Tensor::full({static_cast<size_t>(kH), static_cast<size_t>(kW)}, 255.0f, Device::CUDA).to(DataType::UInt8);
    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, all_keep, static_cast<float>(kSkyPhotoWeight), 2);
    sky_bg.step();
    EXPECT_EQ(sky_bg.values().cpu().to_vector(), sh_before);
    EXPECT_EQ(sky_bg.cubemap_values().cpu().to_vector(), cube_before);
}

TEST(BackgroundShTest, CubemapCrossFaceLaplacianAndErosionFilterWork) {
    constexpr int kRes = 4;
    BackgroundSH sky_bg(3, {.cubemap_res = kRes, .lambda_cube_l2 = 0.0f, .lambda_cube_lap = 500.0f});
    std::vector<float> cube(6 * kRes * kRes * 3, 0.0f);
    // Face 0 (+X) at (x=0, y=1) shares an edge across s=-1 with Face 4 (+Z) at (x=3, y=1).
    const size_t face0_edge = ((0 * kRes + 1) * kRes + 0) * 3;
    const size_t face4_edge = ((4 * kRes + 1) * kRes + (kRes - 1)) * 3;
    cube[face4_edge + 0] = 1.0f;
    sky_bg.set_cubemap_residual_values(cube);

    sky_bg.zero_grad();
    sky_bg.step();
    const auto updated = sky_bg.cubemap_residual_values();
    EXPECT_GT(updated[face0_edge + 0], 1e-4f) << "face 0 border texel should diffuse across cube edge from face 4";

    // Erosion radius=2 rejects a 3x3 segment island surrounded by Keep (255), while accepting a >=5x5 interior.
    const auto cam = make_camera(test_rot(), 16, 16);
    std::vector<uint8_t> small_island(16 * 16, 255);
    for (int y = 6; y <= 8; ++y)
        for (int x = 6; x <= 8; ++x)
            small_island[static_cast<size_t>(y * 16 + x)] = 128;
    const Tensor island_t = Tensor::from_vector(
                                std::vector<float>(small_island.begin(), small_island.end()), {16, 16}, Device::CUDA)
                                .to(DataType::UInt8);
    const Tensor gt_t = Tensor::full({3, 16, 16}, 0.9f, Device::CUDA);

    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, island_t, 1.0f, 2);
    for (const float gv : sky_bg.grad().to_vector())
        EXPECT_EQ(gv, 0.0f);

    std::vector<uint8_t> wide_patch(16 * 16, 255);
    for (int y = 4; y <= 10; ++y)
        for (int x = 4; x <= 10; ++x)
            wide_patch[static_cast<size_t>(y * 16 + x)] = 128;
    const Tensor wide_t = Tensor::from_vector(
                              std::vector<float>(wide_patch.begin(), wide_patch.end()), {16, 16}, Device::CUDA)
                              .to(DataType::UInt8);
    sky_bg.zero_grad();
    sky_bg.backward_segment_and_ignore(*cam, gt_t, wide_t, 1.0f, 2);
    EXPECT_NE(sky_bg.grad().to_vector()[0], 0.0f);
}
