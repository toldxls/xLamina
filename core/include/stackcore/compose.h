// After the depth map: the refinement pass (fusion._w_refine + the assembly
// in run()), the smoothed depth, the dual composition pass (_w_b2dual) and
// its mix, and finalize (A, B0, C and the pyramid variants).
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "stackcore/fold.h"
#include "stackcore/imgops.h"

namespace stackcore {

// ---- refinement pass: fine-scale focus argmax within +-R frames of the SGM depth

struct RefineState {           // one per GPU, output resolution
    int dev = -1, w = 0, h = 0;
    float* bw = nullptr;       // best fine fm within range, init -inf
    int16_t* iw = nullptr;     // its frame
    // Twin rejection (alloc_twin; FINDINGS 57): the best below the smooth depth, the best above it, and the best
    // within 1.5 frames of it, each with its frame. A dark speck out of focus is a rim that passes a pixel beside it
    // twice, as far before the speck's own depth as after it: two peaks of similar height, the same distance either
    // side of the smooth depth. Such a pair is not a surface, and the pixel keeps the centre (refine_depth).
    float *bb = nullptr, *ba = nullptr, *bc = nullptr;
    int16_t *ib = nullptr, *ia = nullptr, *ic = nullptr;
    void alloc(int dev, int w, int h);
    bool alloc_twin();         // after alloc; false (and nothing kept) when the card has no room for it
    void free_twin();
    void free();
};

struct RefineScratch {         // per slot
    int w = 0, h = 0;
    float *y = nullptr, *t1 = nullptr, *t2 = nullptr, *fm = nullptr;
    DevGaussian g08, g_fm, g_norm;
    void alloc(int w, int h, float fm_sigma);
    void free();
};

// fm = focus_measure_rgb(img, refine_fm_r, normalized=True)
void refine_measure(const float* d_img, RefineScratch& sc, cudaStream_t s);
// the restricted argmax: fw = |D - k| <= R ? fm : -inf; _take rule
void refine_accumulate(RefineState& st, int k, const float* d_fm, const float* d_depth, int R, cudaStream_t s);

// the refined depth so far at 1/down (frame index / (K-1), grey x3), for a live view
// the kernel only: see fold.h image_preview_kernel
void refine_preview_kernel(const RefineState& st, int K, int down, float* d_out, int& pw, int& ph, cudaStream_t s);

struct HostRefine {
    int w = 0, h = 0;
    std::vector<float> bw;
    std::vector<int16_t> iw;
};
HostRefine download(const RefineState& st);
void merge_into(HostRefine& a, const HostRefine& b);
void merge_device(RefineState& a, const RefineState& b);   // a = merge(a, b) on a's device, same rule

// depth_s <- where(blur(conf) > 0.5 & spill_up < 0.3, median3(where(isfinite(bw), iw, depth_s)), depth_s)
// (all on the current device; host vectors in and out)
void refine_depth(std::vector<float>& depth_s, const std::vector<float>& conf, const std::vector<float>& spill, int dw, int dh,
                  const RefineState& r, int ow, int oh, double scale, cudaStream_t s, float island = 0.f);   // r on the current device
// island > 0 (frames; needs r's twin planes): a pixel the fine focus moved further than that from the smooth depth
// keeps the move only if it is joined, through pixels moved to within 1.5 frames of it, to a place the fine focus
// left within `island` of the smooth depth: the side of a depth edge is, an isolated patch on a surface is not
// (something sharp inside or behind a translucent crystal, FINDINGS 57). A patch that is not takes the best frame
// within 1.5 of the smooth depth.

// ---- glow guard (StackOptions::glow_guard): no frame beside a strong edge in which that edge's blur lies on it
//
// A sharp edge out of focus spreads over the background beside it: by a few px a frame or two away, by tens of px
// tens of frames away. The fine depth of featureless background there is whatever frame drew the rim of that blur
// most strongly, or the background's own frame far behind, and either shows the edge's light on the background: the
// soft band and the glow round a crystal. The frames themselves say where that light starts. Per cell of the depth
// grid, the smoothed brightness kept from the depth stage (h_lum: K planes of dw x dh, float16) is followed from the
// frame of the nearest strong edge (a source: gradient of the guide, sigma 2 sensor px, at least t_src) toward the
// cell's own frames for as long as it is no brighter than in the source's frame (by more than eps: the guard takes light
// away and never adds any, a frame in which the cell is darker stays open); the frames past that
// point are closed to the cell's weak pixels (gradient under `weak` of the brightness around them, per sensor px), which
// take the last open one. Pixels with
// detail of their own keep their frame, and so does everything on the bright side of its edge (brighter in the
// source's frame than the edge itself: the edge's blur takes light from that side). A source two or four times stronger is taken instead of the nearest one
// when the cell is darker in its frame (the glow of a large crystal over small detail nearer by).
struct GlowParams {
    float t_src = 0.015f;                       // luma per sensor px
    float weak = 0.012f;                        // gradient / local brightness, per sensor px
    float eps_abs = 0.008f, eps_rel = 0.06f;    // the brightness may differ by max(eps_abs, eps_rel x its value)
    int tiers = 3;
};
// depth_s in place; d_guide (ow x oh) on the current device. Returns the share of pixels moved by 2 frames or more.
double glow_guard(std::vector<float>& depth_s, const float* d_guide, int ow, int oh, double scale, const uint16_t* h_lum,
                  int dw, int dh, int K, const GlowParams& p, cudaStream_t s);

// depth_smooth = clip(guided_filter(guide, median5(median5(depth_s)), max(2, round(40 scale)), 2e-3), 0, n-1)
std::vector<float> smooth_depth(const std::vector<float>& depth_s, const float* d_guide_full, int ow, int oh, double scale, int n,
                                cudaStream_t s);

// ---- composition pass

struct ComposeState {          // one per GPU
    int dev = -1, w = 0, h = 0;
    double *n1 = nullptr, *d1 = nullptr, *n2 = nullptr, *d2 = nullptr;   // narrow (x3, x1), smooth (x3, x1)
    double *n3 = nullptr, *d3 = nullptr;   // B by steps: the fine depth's frames with a short fade between them (x3, x1), or null
    double *n4 = nullptr, *d4 = nullptr;   // the same with a wide fade, at 1/4 size (w4 x h4; x3, x1)
    int w4 = 0, h4 = 0;
    void alloc(int dev, int w, int h);         // n1, d1, n2, d2: the composition up to 1.1.1
    void alloc_steps(int dev, int w, int h);   // n3, d3, n4, d4: B by steps (one or the other)
    void free();
};

struct ComposeScratch {        // per slot
    int w = 0, h = 0;
    float *lab = nullptr, *wn = nullptr, *tmp = nullptr;
    float *lab4 = nullptr, *tmp4 = nullptr, *img4 = nullptr;   // B by steps: the frame and its label at 1/4 size
    int w4 = 0, h4 = 0;
    DevGaussian g_s1, g_s2, g_s4;   // g_s2, g_s4: the short and wide fades of B by steps, built when fade_sigma > 0
    void alloc(int w, int h, float soft_sigma, float fade_sigma = 0.f, float wide_sigma = 0.f);
    void free();
};

// frames that contribute: any |D - k| < 0.5 or any |Ds - k| < wmax (the widest blend in use; 1 = the reference)
std::vector<int> compose_frames(const std::vector<float>& depth_s, const std::vector<float>& depth_smooth, int n, float wmax = 1.f);
// lab = |D - k| < 0.5 blurred (soft labels); wi = clip(1 - |Ds - k| / w, 0, 1) with w from d_W (nullptr: 1, the
// reference); accumulate both compositions
void compose_frame(ComposeState& st, int k, const float* d_img, const float* d_D, const float* d_Ds, ComposeScratch& sc,
                   cudaStream_t s, const float* d_W = nullptr);
// the blend width per output pixel from the flat mask at depth resolution: 1 + flat * (wflat - 1) (FINDINGS 41)
void flat_width_map(const float* d_flat, int dw, int dh, float* d_W, int ow, int oh, float wflat, cudaStream_t s);

// the composition so far at 1/down (narrow labels), for a live view
void compose_preview_kernel(const ComposeState& st, int down, float* d_out, int& pw, int& ph, cudaStream_t s);

struct HostCompose {
    int w = 0, h = 0;
    std::vector<double> n1, d1, n2, d2;
};
HostCompose download(const ComposeState& st);
void merge_into(HostCompose& a, const HostCompose& b);
void merge_device(ComposeState& a, const ComposeState& b);   // a += b on a's device

// b1 = n1 / d1, b2 = n2 / d2, mixed by fine detail and focus confidence -> B (float RGB, host)
std::vector<float> compose_mix(const ComposeState& c, const std::vector<float>& conf, int ow, int oh, double scale, cudaStream_t s);   // c on the current device

// B by steps (StackOptions::b_steps): every pixel from the frame the fine depth names (the depth rounded and kept inside the stack), with a fade
// between neighbouring pixels' frames: short (the scratch's fade_sigma) where the result has fine detail or the depth
// is sure, wide (wide_sigma) elsewhere, so that a step in depth across featureless background is a gradient and not
// an edge. No frame between the two sides of a step is used (sliding the depth through those draws the defocus rings
// of whatever is near as a line along the step). The wide version is made at 1/4 size: it is used only where there
// is no detail.
void steps_frames(const std::vector<float>& depth_s, int n, std::vector<int>& ks);   // adds the frames it needs to ks (kept sorted)
// after compose_frame for the same frame and slot (uses its scratch)
void compose_frame_steps(ComposeState& st, int k, const float* d_img, const float* d_D, int nframes, ComposeScratch& sc, cudaStream_t s);
std::vector<float> compose_steps(const ComposeState& c, const std::vector<float>& conf, int ow, int oh, double scale, cudaStream_t s);   // c on the current device

// ---- finalize

struct FinalParams {
    float agree = 3.f, dominance = 4.f, noise_k = 3.f, glint_agree = 6.f;
    int coarse_b_level = 3;
    // C's smoothing: pyramid detail below c_smoothing x the noise sigma of its level is taken
    // from B instead of the argmax frame (which in flat areas picks the noisiest frame).
    // 0 = the raw selection; 3 = the same gate as Cn.
    float c_smoothing = 0.f;
    // Cx (FINDINGS 50): at levels >= 1 a coefficient whose frame disagrees with B's depth by more than `agree` is
    // taken from B unless the finer level supports the choice: at least support_min of the 2x2 finer pixels under
    // it chose a frame within support_near of it. A defocus glow or rim has energy at the coarse levels only (the
    // fine levels under it pick noise or the in-focus structure), real detail that B missed has the same frame at
    // every level. Replaces CB's dominance test, which let the glow through wherever C's energy dwarfed B's.
    int support_near = 4, support_min = 2;
    std::vector<std::string> outputs;   // which outputs to compute (plus what they depend on); empty = all
};

// Outputs by name (A, B, B0, C, CB, Cn, CBn, Cx, Cd, Cg, Cg2, H), float RGB on the host.
struct FinalOutputs {
    std::vector<std::string> names;
    std::vector<std::vector<float>> images;
};
FinalOutputs finalize(const FoldState& st, const std::vector<float>& noise_mad, const std::vector<float>& depth_s,
                      const std::vector<float>& b_img, const FinalParams& p, cudaStream_t s);   // st on the current device

// noise per level from two adjacent frames' Laplacian pyramids: 1.4826 median(|(pa - pb) @ LUMA|) / sqrt 2
std::vector<float> noise_from_pair(const float* d_img_a, const float* d_img_b, int w, int h, int levels, cudaStream_t s);

// 16-bit RGB TIFF (uncompressed, one strip), values clipped to [0, 1] like frames.write_rgb16;
// `icc` (may be empty) is embedded as the ICC profile so the colours keep their meaning. Written as <path>.tmp and
// renamed over the target, so a failed write leaves the previous file whole; `why` takes the reason for a failure
bool write_tiff_rgb16(const std::string& path, const std::vector<float>& rgb, int w, int h,
                      const std::vector<uint8_t>& icc = {}, std::string* why = nullptr);

}  // namespace stackcore
