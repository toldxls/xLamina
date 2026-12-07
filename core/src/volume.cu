#include "stackcore/volume.h"

#include <stdexcept>
#include <string>

namespace stackcore {

#define CK(x)                                                                                        \
    do {                                                                                             \
        cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
    } while (0)

namespace {

inline unsigned blocks1(size_t n) { return (unsigned)((n + 255) / 256); }

// max(fm - noise m, 0) / (m^2 + floor^2)
__global__ void k_normalise(const float* __restrict__ fm, const float* __restrict__ m, float* __restrict__ out, size_t n, float floor2,
                            float noise = 0.f) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float mm = m[i];
        out[i] = fmaxf(fm[i] - noise * mm, 0.f) / (mm * mm + floor2);
    }
}

// out[j] = fm / max(m, 0.001) at every 4th px of every 4th row
__global__ void k_ratio_sub4(const float* __restrict__ fm, const float* __restrict__ m, float* __restrict__ out, int w, int w4, int h4) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w4 || y >= h4) return;
    size_t i = (size_t)(4 * y) * w + 4 * x;
    out[(size_t)y * w4 + x] = fm[i] / fmaxf(m[i], 1e-3f);
}

// the energy noise alone gives a focus measure, per unit of brightness: p.fine_noise, or measured in this frame.
// d_tmp: n floats of scratch
static float fine_noise_of(const VolumeParams& p, const float* d_e, const float* d_m, float* d_tmp, int w, int h, cudaStream_t s) {
    if (p.fine_noise >= 0.f) return p.fine_noise;
    int w4 = w / 4, h4 = h / 4;
    if (w4 < 8 || h4 < 8) return 0.f;
    size_t m = (size_t)w4 * h4;
    dim3 blk(16, 16), grd((w4 + 15) / 16, (h4 + 15) / 16);
    k_ratio_sub4<<<grd, blk, 0, s>>>(d_e, d_m, d_tmp, w, w4, h4);
    return -p.fine_noise * percentile(d_tmp, d_tmp + m, m, 25.0, s);
}

// a = max(a, b)
__global__ void k_max_into(float* __restrict__ a, const float* __restrict__ b, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) a[i] = fmaxf(a[i], b[i]);
}

// guided filter coefficients: a = (mIp - mI mp) / (vI + eps), b = mp - a mI
__global__ void k_gf_ab(const float* __restrict__ mI, const float* __restrict__ vI, const float* __restrict__ mp,
                        const float* __restrict__ mIp, float* __restrict__ a, float* __restrict__ b, size_t n, float eps) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float cIp = mIp[i] - mI[i] * mp[i];
    float av = cIp / (vI[i] + eps);
    a[i] = av;
    b[i] = mp[i] - av * mI[i];
}

// out = sqrt(max(box_a * guide + box_b, 0))
__global__ void k_gf_out(const float* __restrict__ ba, const float* __restrict__ bb, const float* __restrict__ guide,
                         float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = sqrtf(fmaxf(ba[i] * guide[i] + bb[i], 0.f));
}

// vI = box(I^2) - mI^2
__global__ void k_var(const float* __restrict__ mII, const float* __restrict__ mI, float* __restrict__ vI, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) vI[i] = mII[i] - mI[i] * mI[i];
}

}  // namespace

void VolumeScratch::alloc(int ow_, int oh_, const VolumeParams& p) {
    ow = ow_; oh = oh_; dw = p.dw; dh = p.dh;
    size_t n = (size_t)dw * dh;
    CK(cudaMalloc(&img_d, n * 3 * sizeof(float)));
    CK(cudaMalloc(&y, n * sizeof(float)));
    CK(cudaMalloc(&t1, n * sizeof(float)));
    CK(cudaMalloc(&t2, n * sizeof(float)));
    CK(cudaMalloc(&t3, n * sizeof(float)));
    g08.build(0.8);
    g_fm.build(p.fm_radius);
    g_norm.build(3.0 * p.fm_radius);
    g_lum.build(2.0 * p.fm_radius);
    rz.build(ow, oh, dw, dh);
    dw2 = dh2 = 0;
    if (p.two_scale && dw >= 32 && dh >= 32) {
        dw2 = (dw + 1) / 2; dh2 = (dh + 1) / 2;
        size_t m = (size_t)dw2 * dh2;
        CK(cudaMalloc(&img2, m * 3 * sizeof(float)));
        CK(cudaMalloc(&y2, m * sizeof(float)));
        CK(cudaMalloc(&u1, m * sizeof(float)));
        CK(cudaMalloc(&u2, m * sizeof(float)));
        CK(cudaMalloc(&u3, m * sizeof(float)));
        g_fm2.build(std::max(0.8, 0.5 * p.fm_radius));   // the same window on the sensor
        g_norm2.build(std::max(0.8, 1.5 * p.fm_radius));
        rz2.build(ow, oh, dw2, dh2);
    }
}

void VolumeScratch::free() {
    cudaFree(img_d); cudaFree(y); cudaFree(t1); cudaFree(t2); cudaFree(t3);
    g08.free(); g_fm.free(); g_norm.free(); g_lum.free();
    rz.free();
    if (dw2) {
        cudaFree(img2); cudaFree(y2); cudaFree(u1); cudaFree(u2); cudaFree(u3);
        img2 = y2 = u1 = u2 = u3 = nullptr;
        g_fm2.free(); g_norm2.free(); rz2.free();
        dw2 = dh2 = 0;
    }
}

void volume_slice(const float* d_img_out, const VolumeParams& p, VolumeScratch& sc, void* d_fm16, void* d_lum16, cudaStream_t s) {
    size_t n = (size_t)sc.dw * sc.dh;
    sc.rz.run(d_img_out, sc.img_d, 3, s);                       // cv2.resize INTER_AREA
    luma(sc.img_d, sc.y, n, s);
    gaussian_blur(sc.y, sc.t2, sc.t1, sc.dw, sc.dh, sc.g08, s);   // focus_measure_rgb(normalized=True)
    laplacian3_sq(sc.t2, sc.t1, sc.dw, sc.dh, s);
    gaussian_blur(sc.t1, sc.t3, sc.t2, sc.dw, sc.dh, sc.g_fm, s);
    gaussian_blur(sc.y, sc.t1, sc.t2, sc.dw, sc.dh, sc.g_norm, s);
    k_normalise<<<blocks1(n), 256, 0, s>>>(sc.t3, sc.t1, sc.t2, n, 0.02f * 0.02f,
                                           sc.dw2 ? fine_noise_of(p, sc.t3, sc.t1, sc.t2, sc.dw, sc.dh, s) : 0.f);
    if (sc.dw2) {   // the same measure on the half grid, brought up to this one; the larger of the two
        size_t m = (size_t)sc.dw2 * sc.dh2;
        sc.rz2.run(d_img_out, sc.img2, 3, s);
        luma(sc.img2, sc.y2, m, s);
        gaussian_blur(sc.y2, sc.u2, sc.u1, sc.dw2, sc.dh2, sc.g08, s);
        laplacian3_sq(sc.u2, sc.u1, sc.dw2, sc.dh2, s);
        gaussian_blur(sc.u1, sc.u3, sc.u2, sc.dw2, sc.dh2, sc.g_fm2, s);
        gaussian_blur(sc.y2, sc.u1, sc.u2, sc.dw2, sc.dh2, sc.g_norm2, s);
        k_normalise<<<blocks1(m), 256, 0, s>>>(sc.u3, sc.u1, sc.u2, m, 0.02f * 0.02f);
        resize_linear(sc.u2, sc.dw2, sc.dh2, sc.t3, sc.dw, sc.dh, s);
        k_max_into<<<blocks1(n), 256, 0, s>>>(sc.t2, sc.t3, n);
    }
    f32_to_f16(sc.t2, d_fm16, n, s);
    gaussian_blur(sc.y, sc.t1, sc.t2, sc.dw, sc.dh, sc.g_lum, s);   // lum = blur(luma, 2 fm_radius)
    f32_to_f16(sc.t1, d_lum16, n, s);
}

// out = (b - a) / sqrt 2: the noise of one frame from the difference of two
__global__ void k_diff_half(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ out, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = (b[i] - a[i]) * 0.70710678f;
}

float depth_noise_floor(const float* d_a_out, const float* d_b_out, const VolumeParams& p, VolumeScratch& sc, cudaStream_t s) {
    size_t n = (size_t)sc.dw * sc.dh;
    sc.rz.run(d_a_out, sc.img_d, 3, s);
    luma(sc.img_d, sc.y, n, s);                                          // y = luma of frame a
    gaussian_blur(sc.y, sc.t1, sc.t2, sc.dw, sc.dh, sc.g_norm, s);        // t1 = the normaliser, from frame a
    sc.rz.run(d_b_out, sc.img_d, 3, s);
    luma(sc.img_d, sc.t2, n, s);                                         // t2 = luma of frame b
    k_diff_half<<<blocks1(n), 256, 0, s>>>(sc.y, sc.t2, sc.t3, n);       // t3 = the noise image
    gaussian_blur(sc.t3, sc.t2, sc.y, sc.dw, sc.dh, sc.g08, s);           // the slice's chain on it
    laplacian3_sq(sc.t2, sc.t3, sc.dw, sc.dh, s);
    gaussian_blur(sc.t3, sc.t2, sc.y, sc.dw, sc.dh, sc.g_fm, s);
    k_normalise<<<blocks1(n), 256, 0, s>>>(sc.t2, sc.t1, sc.t3, n, 0.02f * 0.02f);
    if (p.agg_r > 0) box_filter(sc.t3, sc.t2, sc.y, sc.dw, sc.dh, p.agg_r, s);   // the aggregation's mean
    else CK(cudaMemcpyAsync(sc.t2, sc.t3, n * sizeof(float), cudaMemcpyDeviceToDevice, s));
    relu_sqrt(sc.t2, n, s);
    return percentile(sc.t2, sc.t3, n, 50.0, s);
}

void collapse_pyramid(const std::vector<const float*>& d_coef, const float* d_base_f, const std::vector<LevelShape>& shapes,
                      float* d_out, float* d_tmp, float* d_up, cudaStream_t s) {
    int levels = (int)shapes.size();
    // cur alternates between d_out and d_tmp; pyrUp always goes through d_up; the top level is the base itself
    const float* cur = d_base_f;
    float* bufs[2] = {d_out, d_tmp};
    int which = 0;
    for (int l = levels - 2; l >= 0; --l) {
        float* dst = bufs[which];
        pyr_up_rgb(cur, shapes[l + 1].w, shapes[l + 1].h, d_up, shapes[l].w, shapes[l].h, s);
        size_t n3 = (size_t)shapes[l].w * shapes[l].h * 3;
        add(d_up, d_coef[l], dst, n3, s);
        cur = dst;
        which ^= 1;
    }
    if (cur != d_out) CK(cudaMemcpyAsync(d_out, cur, (size_t)shapes[0].w * shapes[0].h * 3 * sizeof(float), cudaMemcpyDeviceToDevice, s));
}

void GuideStats::build(const float* d_guide, int w_, int h_, int r_, cudaStream_t s) {
    w = w_; h = h_; r = r_;
    size_t n = (size_t)w * h;
    for (float** p : {&mI, &vI, &t1, &t2, &t3, &t4, &t5}) CK(cudaMalloc(p, n * sizeof(float)));
    box_filter(d_guide, mI, t1, w, h, r, s);
    mul(d_guide, d_guide, t2, n, s);
    box_filter(t2, t3, t1, w, h, r, s);
    k_var<<<blocks1(n), 256, 0, s>>>(t3, mI, vI, n);
}

void GuideStats::free() {
    for (float* p : {mI, vI, t1, t2, t3, t4, t5}) cudaFree(p);
    mI = vI = t1 = t2 = t3 = t4 = t5 = nullptr;
}

void aggregate_slice(const float* d_guide, const GuideStats& gs, const void* d_fm16, float* d_V, float eps, cudaStream_t s) {
    size_t n = (size_t)gs.w * gs.h;
    float *src = gs.t1, *mp = gs.t2, *mIp = gs.t3, *a = gs.t4, *b = gs.t5;
    f16_to_f32(d_fm16, src, n, s);
    box_filter(src, mp, d_V, gs.w, gs.h, gs.r, s);          // mp = box(p)       (d_V as scratch)
    mul(d_guide, src, mIp, n, s);
    box_filter(mIp, mIp, d_V, gs.w, gs.h, gs.r, s);         // mIp = box(I p)    (in place via the row pass into d_V)
    k_gf_ab<<<blocks1(n), 256, 0, s>>>(gs.mI, gs.vI, mp, mIp, a, b, n, eps);
    box_filter(a, src, d_V, gs.w, gs.h, gs.r, s);           // box(a) -> src
    box_filter(b, mp, d_V, gs.w, gs.h, gs.r, s);            // box(b) -> mp
    k_gf_out<<<blocks1(n), 256, 0, s>>>(src, mp, d_guide, d_V, n);
}

}  // namespace stackcore
