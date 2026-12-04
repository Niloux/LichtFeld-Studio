/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#if defined(__CUDACC__)
#define LFS_SH_HD __host__ __device__ __forceinline__
#else
#define LFS_SH_HD inline
#endif

namespace lfs::core {

    inline constexpr int kSkyboxShMaxDegree = 3;
    inline constexpr int kSkyboxShMaxCoeffs = (kSkyboxShMaxDegree + 1) * (kSkyboxShMaxDegree + 1);
    inline constexpr float kSkyboxShColorOffset = 0.5f;

    LFS_SH_HD constexpr int skybox_sh_num_coeffs(const int degree) noexcept {
        return (degree + 1) * (degree + 1);
    }

    // Real spherical harmonics of unit direction (x, y, z) up to degree 3, matching the splat SH convention.
    template <int Degree, typename T>
    LFS_SH_HD void eval_sh_basis(const T x, const T y, const T z, T* out) noexcept {
        static_assert(Degree >= 0 && Degree <= kSkyboxShMaxDegree, "SH degree must be within 0..3");
        out[0] = T(0.28209479177387814);
        if constexpr (Degree >= 1) {
            constexpr T C1 = T(0.4886025119029199);
            out[1] = -C1 * y;
            out[2] = C1 * z;
            out[3] = -C1 * x;
        }
        if constexpr (Degree >= 2) {
            const T xx = x * x, yy = y * y, zz = z * z;
            const T xy = x * y, yz = y * z, xz = x * z;
            out[4] = T(1.0925484305920792) * xy;
            out[5] = T(-1.0925484305920792) * yz;
            out[6] = T(0.31539156525252005) * (T(2) * zz - xx - yy);
            out[7] = T(-1.0925484305920792) * xz;
            out[8] = T(0.5462742152960396) * (xx - yy);
            if constexpr (Degree >= 3) {
                out[9] = T(-0.5900435899266435) * y * (T(3) * xx - yy);
                out[10] = T(2.890611442640554) * xy * z;
                out[11] = T(-0.4570457994644658) * y * (T(4) * zz - xx - yy);
                out[12] = T(0.3731763325901154) * z * (T(2) * zz - T(3) * xx - T(3) * yy);
                out[13] = T(-0.4570457994644658) * x * (T(4) * zz - xx - yy);
                out[14] = T(1.445305721320277) * z * (xx - yy);
                out[15] = T(-0.5900435899266435) * x * (xx - T(3) * yy);
            }
        }
    }

    struct SkyboxSHSnapshot {
        int degree = kSkyboxShMaxDegree;
        std::uint64_t revision = 0;
        std::array<float, 3 * kSkyboxShMaxCoeffs> coeffs{}; // [K, 3] row-major, K = (degree + 1)^2 <= 16
        std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};    // Unit scene up axis in training data world space
        int cubemap_res = 0;                                // 0 = SH only; >0 = 6 x R x R residual cubemap
        std::vector<float> cubemap_residual;                // [6 * R * R * 3] row-major [face][y][x][c]
    };

    // Maps unit direction (x, y, z) to cubemap face [0..5] (+X,-X,+Y,-Y,+Z,-Z) and face UV in [0, 1].
    LFS_SH_HD void cubemap_dir_to_face_uv(
        const float x,
        const float y,
        const float z,
        int& face,
        float& u,
        float& v) noexcept {
        const float ax = fabsf(x);
        const float ay = fabsf(y);
        const float az = fabsf(z);
        float ma = 1.0f;
        float sc = 0.0f;
        float tc = 0.0f;
        if (ax >= ay && ax >= az) {
            ma = ax > 1e-20f ? ax : 1e-20f;
            if (x >= 0.0f) {
                face = 0;
                sc = -z;
                tc = -y;
            } else {
                face = 1;
                sc = z;
                tc = -y;
            }
        } else if (ay >= az) {
            ma = ay > 1e-20f ? ay : 1e-20f;
            if (y >= 0.0f) {
                face = 2;
                sc = x;
                tc = z;
            } else {
                face = 3;
                sc = x;
                tc = -z;
            }
        } else {
            ma = az > 1e-20f ? az : 1e-20f;
            if (z >= 0.0f) {
                face = 4;
                sc = x;
                tc = -y;
            } else {
                face = 5;
                sc = -x;
                tc = -y;
            }
        }
        const float raw_u = 0.5f * (sc / ma + 1.0f);
        const float raw_v = 0.5f * (tc / ma + 1.0f);
        u = raw_u < 0.0f ? 0.0f : (raw_u > 1.0f ? 1.0f : raw_u);
        v = raw_v < 0.0f ? 0.0f : (raw_v > 1.0f ? 1.0f : raw_v);
    }

    // Maps cubemap face texel coordinates (tx, ty) (possibly -1 or res across borders) to an unnormalized 3D direction.
    LFS_SH_HD void cubemap_face_texel_to_dir(
        const int face,
        const float tx,
        const float ty,
        const int res,
        float out_dir[3]) noexcept {
        const float inv_r = 1.0f / static_cast<float>(res > 0 ? res : 1);
        const float s = 2.0f * (tx + 0.5f) * inv_r - 1.0f;
        const float t = 2.0f * (ty + 0.5f) * inv_r - 1.0f;
        switch (face) {
        case 0: out_dir[0] =  1.0f; out_dir[1] = -t;    out_dir[2] = -s;    break;
        case 1: out_dir[0] = -1.0f; out_dir[1] = -t;    out_dir[2] =  s;    break;
        case 2: out_dir[0] =  s;    out_dir[1] =  1.0f; out_dir[2] =  t;    break;
        case 3: out_dir[0] =  s;    out_dir[1] = -1.0f; out_dir[2] = -t;    break;
        case 4: out_dir[0] =  s;    out_dir[1] = -t;    out_dir[2] =  1.0f; break;
        default: out_dir[0] = -s;   out_dir[1] = -t;    out_dir[2] = -1.0f; break;
        }
    }

    // Evaluates bilinearly interpolated RGB residual from [6, res, res, 3] cubemap at unit direction (x, y, z).
    LFS_SH_HD void eval_skybox_cubemap_bilinear(
        const float* cube,
        const int res,
        const float x,
        const float y,
        const float z,
        float out_delta[3]) noexcept {
        if (cube == nullptr || res <= 0) {
            out_delta[0] = out_delta[1] = out_delta[2] = 0.0f;
            return;
        }
        int face = 0;
        float u = 0.0f;
        float v = 0.0f;
        cubemap_dir_to_face_uv(x, y, z, face, u, v);
        const float r_f = static_cast<float>(res);
        const float fx = u * r_f - 0.5f;
        const float fy = v * r_f - 0.5f;
        const int ix = static_cast<int>(floorf(fx));
        const int iy = static_cast<int>(floorf(fy));
        const float wx = fx - static_cast<float>(ix);
        const float wy = fy - static_cast<float>(iy);
        const auto clamp_idx = [res](const int idx) noexcept {
            return idx < 0 ? 0 : (idx >= res ? res - 1 : idx);
        };
        const int x0 = clamp_idx(ix);
        const int x1 = clamp_idx(ix + 1);
        const int y0 = clamp_idx(iy);
        const int y1 = clamp_idx(iy + 1);
        const int face_base = face * res * res;
        const int i00 = (face_base + y0 * res + x0) * 3;
        const int i10 = (face_base + y0 * res + x1) * 3;
        const int i01 = (face_base + y1 * res + x0) * 3;
        const int i11 = (face_base + y1 * res + x1) * 3;
        const float w00 = (1.0f - wx) * (1.0f - wy);
        const float w10 = wx * (1.0f - wy);
        const float w01 = (1.0f - wx) * wy;
        const float w11 = wx * wy;
        for (int c = 0; c < 3; ++c) {
            out_delta[c] = w00 * cube[i00 + c] + w10 * cube[i10 + c] +
                           w01 * cube[i01 + c] + w11 * cube[i11 + c];
        }
    }

    // Unclamped SH skybox sum in training data world space.
    LFS_SH_HD void eval_skybox_sh_unclamped(
        const float* coeffs,
        const int degree_in,
        const float x,
        const float y,
        const float z,
        float out_rgb[3]) noexcept {
        const int degree = degree_in < 0 ? 0 : (degree_in > kSkyboxShMaxDegree ? kSkyboxShMaxDegree : degree_in);
        float r = kSkyboxShColorOffset;
        float g = kSkyboxShColorOffset;
        float b = kSkyboxShColorOffset;
        auto add_term = [&](const int k, const float bk) noexcept {
            const int base = 3 * k;
            r += coeffs[base + 0] * bk;
            g += coeffs[base + 1] * bk;
            b += coeffs[base + 2] * bk;
        };
        add_term(0, 0.28209479177387814f);
        if (degree >= 1) {
            constexpr float C1 = 0.4886025119029199f;
            add_term(1, -C1 * y);
            add_term(2, C1 * z);
            add_term(3, -C1 * x);
        }
        if (degree >= 2) {
            const float xx = x * x, yy = y * y, zz = z * z;
            const float xy = x * y, yz = y * z, xz = x * z;
            add_term(4, 1.0925484305920792f * xy);
            add_term(5, -1.0925484305920792f * yz);
            add_term(6, 0.31539156525252005f * (2.0f * zz - xx - yy));
            add_term(7, -1.0925484305920792f * xz);
            add_term(8, 0.5462742152960396f * (xx - yy));
            if (degree >= 3) {
                add_term(9, -0.5900435899266435f * y * (3.0f * xx - yy));
                add_term(10, 2.890611442640554f * xy * z);
                add_term(11, -0.4570457994644658f * y * (4.0f * zz - xx - yy));
                add_term(12, 0.3731763325901154f * z * (2.0f * zz - 3.0f * xx - 3.0f * yy));
                add_term(13, -0.4570457994644658f * x * (4.0f * zz - xx - yy));
                add_term(14, 1.445305721320277f * z * (xx - yy));
                add_term(15, -0.5900435899266435f * x * (xx - 3.0f * yy));
            }
        }
        out_rgb[0] = r;
        out_rgb[1] = g;
        out_rgb[2] = b;
    }

    // Host/device evaluation of raw SH + optional residual cubemap in training data world space, rectified at 0.
    // Accumulates directly without a local basis array so CUDA callers stay register-only (LOCAL:0 STACK:0).
    LFS_SH_HD void eval_skybox_rgb_raw(
        const float* coeffs,
        const int degree_in,
        const float* cube,
        const int cube_res,
        const float x,
        const float y,
        const float z,
        float out_rgb[3]) noexcept {
        float rgb[3];
        eval_skybox_sh_unclamped(coeffs, degree_in, x, y, z, rgb);
        if (cube != nullptr && cube_res > 0) {
            float delta[3];
            eval_skybox_cubemap_bilinear(cube, cube_res, x, y, z, delta);
            rgb[0] += delta[0];
            rgb[1] += delta[1];
            rgb[2] += delta[2];
        }
        out_rgb[0] = rgb[0] > 0.0f ? rgb[0] : 0.0f;
        out_rgb[1] = rgb[1] > 0.0f ? rgb[1] : 0.0f;
        out_rgb[2] = rgb[2] > 0.0f ? rgb[2] : 0.0f;
    }

    // Host/device evaluation of raw SH skybox coeffs [K, 3] in training data world space, rectified at 0.
    // Accumulates directly without a local basis array so CUDA callers stay register-only (LOCAL:0 STACK:0).
    LFS_SH_HD void eval_skybox_sh_rgb_raw(
        const float* coeffs,
        const int degree_in,
        const float x,
        const float y,
        const float z,
        float out_rgb[3]) noexcept {
        eval_skybox_rgb_raw(coeffs, degree_in, nullptr, 0, x, y, z, out_rgb);
    }

    // Evaluates the learned SH + cubemap skybox in training data world space for a unit direction (x, y, z).
    [[nodiscard]] inline std::array<float, 3> eval_skybox_sh_rgb(
        const SkyboxSHSnapshot& snapshot,
        const float x,
        const float y,
        const float z) noexcept {
        const float* cube = nullptr;
        if (snapshot.cubemap_res > 0) {
            const std::size_t expected =
                std::size_t{6} * static_cast<std::size_t>(snapshot.cubemap_res) *
                static_cast<std::size_t>(snapshot.cubemap_res) * std::size_t{3};
            if (snapshot.cubemap_residual.size() == expected) {
                cube = snapshot.cubemap_residual.data();
            }
        }
        float rgb[3];
        eval_skybox_rgb_raw(snapshot.coeffs.data(), snapshot.degree, cube, snapshot.cubemap_res, x, y, z, rgb);
        return {rgb[0], rgb[1], rgb[2]};
    }

} // namespace lfs::core

#undef LFS_SH_HD
