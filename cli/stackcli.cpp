// stackcli: headless runner (DESIGN.md repo layout). Step 1 commands:
//
//   stackcli probe  FILE.tif                       TIFF layout as the reader sees it
//   stackcli dump   FILE.tif OUT.f32 [--gpu N]     read -> GPU -> float RGB -> raw file (H x W x 3 float32)
//   stackcli stream DIR [--prefix IMG_] [--gpus 0,1] [--streams 3] [--readers 16] [--pool N] [--sums OUT.txt]
//                                                  stream every frame through the GPUs: throughput + per-frame checksums
//   stackcli warp   FILE.tif OUT.f32 --z ZR,ZI --t TX,TY --rect X0,Y0,X1,Y1 [--scale 1|0.5] [--quantize] [--gpu N]
//                                                  read -> GPU -> fusion.load_aligned equivalent -> raw float RGB
//   stackcli fold   LIST.txt --rect X0,Y0,X1,Y1 --out DIR [--scale 1|0.5] [--radius-px 6] [--power 4]
//                   [--frames 0,5,9] [--gpus 0,1] [--streams 2] [--readers 16]
//                   [--volume] [--depth-fraction 0.25] [--depth-fm-px 6] [--vol-agg-px 32]
//                                                  pass 1 (A, B0, C pyramid) over the frames in LIST (lines:
//                                                  path zr zi tx ty), one partial state per GPU, merged on the host,
//                                                  written as raw arrays for tools/validate/check_fold.py. With
//                                                  --volume also the depth-map input: per-frame focus/brightness
//                                                  slices at the depth resolution and the guided-filter aggregated
//                                                  focus volume (tools/validate/check_volume.py)
//   stackcli depth  VOLDIR --out DIR [--crop X0,Y0,W,H] [--gpu N] [--dirs 8] ...
//                                                  SGM depth from a `fold --volume` output (tools/validate/check_depth.py)
#include <cuda_runtime.h>
#include "stackcore/testenv.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#include "stackcore/convert.h"
#include "stackcore/depth.h"
#include "stackcore/pipeline.h"
#include "stackcore/tiff.h"
#include "version.h"

namespace fs = std::filesystem;
using namespace stackcore;

#define CK(x)                                                                                   \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) {                                                                \
            fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), "stackcli.cpp", __LINE__); \
            return 1;                                                                           \
        }                                                                                       \
    } while (0)
#define CK_THROW(x)                                                                             \
    do {                                                                                        \
        cudaError_t e_ = (x);                                                                   \
        if (e_ != cudaSuccess) throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(e_)); \
    } while (0)

static int usage() {
    fprintf(stderr,
            "xLamina " XLAMINA_VERSION " - multi-GPU photomicroscopy stacker\n"
            "usage:\n"
            "  stackcli run DIR [DIR2 ...] [--out DIR] [--prefix IMG_] [--scale 1|0.5] [--outputs B,C,Cn] [--ref middle] [--lock-scale 1]\n"
            "               [--fov-mm X | --um-per-px X] [--gpus 0,1] [--streams 2] [--align-scale 0.25] [--baselines 1,2,4,8] [--pair-threads 3]\n"
            "               [--smoothing 0] [--c-radius 0] [--dust-map FILE [--dust-darker 3] [--dust-margin 9]]   align the frames in DIR (TIFF, JPEG; all of them, or those starting with --prefix) and fuse them:\n"
            "               report.json + 16-bit TIFFs in DIR_stacker (or --out). Outputs: A B B0 C CB Cn CBn Cx Cd Cg Cg2 H\n"
            "               B: every pixel from the frame its fine depth names, with a short fade between them (--b-fade 2, px) and\n"
            "                  a wide one where there is no detail (--b-wide 24). --b-steps 0 --depth-fraction 0.5 --flat-blur 256 --vol-agg-px 32: B as up to 1.1.1\n"
            "               Several DIRs are rendered one after the other (a batch): each into its own DIR_stacker, or --out\\<folder name>\n"
            "               Cx: CBn with the finer level's support in place of the dominance test (against the glow of defocused highlights)\n"
            "               --smoothing S: C takes detail weaker than S x the noise from B (0 = raw selection, 2 = the window's default, 3 = Cn)\n"
            "               --strips N: render the frame as N overlapping strips, feathered together, for stacks whose depth volume does not\n"
            "                             fit the GPUs (0 = only when the memory runs short, the default; 1 = never); --strip-overlap 512 (sensor px)\n"
            "               --soft-cutoff 0.9: a frame is reported soft when its focus energy is under this share of its neighbours' (stack.txt, log)\n"
            "               --rs-bands 8 (0 = off) / --band-cycles 3,12: the rolling-shutter probe: each frame's displacement per\n"
            "               row band against its neighbours, and the LED flicker in its row brightness (cycles per frame height); report.json\n"
            "               --fix-rs 1 (default) / --fix-banding 0 (default): correct them in every warp (the measured row offsets, the row gains)\n"
            "               --c-radius R: C aggregates each frame's pyramid energy over R sensor px before choosing, so a strong\n"
            "                             edge's frame wins the band beside it instead of its defocus rims (0 = off, 32 is a good start)\n"
            "               --b-radius R: the same for B's focus volume: each frame's focus slice is blurred over R sensor px\n"
            "                             (isotropic, after the edge-aware aggregation) before the depth map is solved (0 = off)\n"
            "               --halo-prior H (2) / --dark-prior D (1): B's preference for darker frames beside bright objects / in\n"
            "                             featureless pixels; raise H to push the band beside a bright plate to its own frame\n"
            "               --cache 0: read every pass from disk instead of keeping the frames pinned in host memory\n"
            "               depth volume (the GUI's Advanced panel): --radius-px 6 --power 4 --depth-fraction 0.25 --depth-fm-px 6 --vol-agg-px 32\n"
            "               refinement / composition: --refine-r 12 --refine-fm-px 9 --soft-px 3\n"
            "               SGM: --sgm-p1 0.03 --sgm-p2 0.4 (scaled by depth-fraction/0.25 unless --sgm-scale 0), confidence ramp --conf-lo 0.45 --conf-hi 0.65\n"
            "               --interp bicubic: the warp's resampling filter: bilinear | bicubic (the reference) | lanczos3 | lanczos8 (sharpest, slowest)\n"
            "               --conf-noise-ref 0.028 --conf-noise-gamma 1: on a noisier stack the ramp is scaled by (ref / its focus-measure noise\n"
            "                             floor)^gamma, at least 0.5, never above 1: raw (not denoised) frames keep their weak detail (gamma 0 = off)\n"
            "               --dark-reach 24: no dark prior within this many sensor px of sharp content (0 = the 0.5.x behaviour)\n"
            "               --end-vote 48: out-of-range pixels take the end their neighbourhood votes for, over this many sensor px (0 = per pixel)\n"
            "               --flat-blur 256 --flat-reach 24: in regions without texture within the reach, focus slices are box-blurred over the\n"
            "                             blur width (sensor px), so defocused background keeps one depth (0 = off; 128 = the 0.6.4 .. 0.6.21 default)\n"
            "               --flat-min 1: in those regions prefer the frame with the least structure, by this weight (0 = priors decide)\n"
            "               --flat-band W: the band beside sharp detail that takes its frame, W sensor px (0 = the blur width)\n"
            "               --flat-keep S: a weak feature keeps S x (its focus contrast / conf-lo) of its own depth in flat regions (0 = none)\n"
            "               --flat-end argmax: what the background beyond the band takes: argmax = the frame where each pixel's focus measure\n"
            "                             peaks (smoothed, blob by blob; the default since 0.6.16), quiet = the quiet end of the stack\n"
            "                             (the 0.6.4 .. 0.6.15 depth stage; with --flat-blend 0 the 0.6.15 B), loud = the loud end, snap = the\n"
            "                             argmax field snapped to the ends; --flat-end-soft 0.3 = half the width of loud's / snap's transition\n"
            "               --flat-blend 32: in flat regions the composition blends the frames within W of the depth instead of two, so a\n"
            "                             depth ramp through the stack draws no iso-frame rings (0 = off, the two-frame blend everywhere; 16 before 0.6.22)\n"
            "               --b-reference 1: the 0.5.x B exactly (1/4 volume, dark prior 1, none of the 0.6.x additions: no flat regions,\n"
            "                             no noise-adaptive ramp, the SGM argmin's end frames clamped to 1 / K-2 as the prototype)\n"
            "  developer commands:\n"
            "  stackcli probe FILE.tif\n"
            "  stackcli dump FILE.tif OUT.f32 [--gpu N]\n"
            "  stackcli stream DIR [--prefix IMG_] [--gpus 0,1] [--streams 3] [--readers 16] [--pool N] [--sums OUT.txt]\n"
            "  stackcli warp FILE.tif OUT.f32 --z ZR,ZI --t TX,TY --rect X0,Y0,X1,Y1 [--scale 1|0.5] [--interp bicubic] [--quantize] [--gpu N]\n"
            "  stackcli fold LIST.txt --rect X0,Y0,X1,Y1 --out DIR [--scale 1|0.5] [--interp bicubic] [--radius-px 6] [--power 4] [--c-radius 0]\n"
            "                [--frames 0,5,9] [--gpus 0,1] [--streams 2] [--readers 16] [--volume] [--cache 1: the frames pinned, as the stack]\n"
            "  stackcli depth VOLDIR --out DIR [--crop X0,Y0,W,H] [--gpu N] [--dirs 8]\n"
            "  stackcli stack LIST.txt --rect X0,Y0,X1,Y1 --out DIR [--scale 1|0.5] [--gpus 0,1] [--streams 2]\n"
            "                 [--refine-r 12] [--refine-fm-px 9] [--soft-px 3] [--smoothing 0] [--c-radius 0]   the whole fusion -> 16-bit TIFFs\n"
            "  stackcli sweep LIST.txt --rect X0,Y0,X1,Y1 --out DIR --grid GRID.txt [stack options as the base]   one pass 1, then a B per variant\n"
            "                 GRID.txt: one line per set, '--sgm-p1 0.03,0.06 --dark-prior 0,1' = every combination of the comma lists;\n"
            "                 a line 'base' = the base options alone; # comments. Variants write DIR\\<name>\\B.tif; DIR\\sweep.json lists them\n"
            "  stackcli region DIR --out DIR --region X0,Y0,X1,Y1 [--region ...] [--output B] [--grid GRID.txt] [--margin 512] [run's options]\n"
            "                 render DIR as run does, then each region (output px) of that output again: with the same settings, and per grid variant\n"
            "  stackcli align DIR --out DIR [--prefix IMG_] [--align-scale 0.25] [--baselines 1,2,4,8] [--ref middle]\n"
            "                 [--gpus 0,1] [--pairs i:j,...]      alignment -> report.json + list.txt (+ per-pair dump)\n");
    return 2;
}

static void print_info(const fs::path& p, const TiffInfo& t);

static std::vector<double> parse_doubles(const std::string& s) {
    std::vector<double> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) v.push_back(atof(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return v;
}

// read FILE into a device float RGB frame; returns 0 and fills info/d_rgb on success
static int load_frame_to_device(const fs::path& in, TiffInfo& info, float*& d_rgb) {
    info = tiff_probe(in);
    print_info(in, info);
    if (!info.ok()) return 1;
    size_t cap = tiff_buffer_capacity(info.pixel_bytes());
    uint8_t* h = nullptr;
    CK(cudaHostAlloc((void**)&h, cap, cudaHostAllocPortable));
    TiffRead rd = tiff_read_pixels(in, info, h, cap);
    if (!rd.ok()) { fprintf(stderr, "read failed: %s\n", rd.error.c_str()); return 1; }
    printf("  read %zu bytes in %.1f ms (%s), pixels at +%zu\n", rd.bytes, rd.ms, rd.unbuffered ? "unbuffered" : "buffered",
           rd.data_offset_in_buf);
    uint8_t* d_src;
    size_t npx = (size_t)info.width * info.height;
    CK(cudaMalloc(&d_src, rd.bytes));
    CK(cudaMalloc(&d_rgb, npx * 3 * sizeof(float)));
    CK(cudaMemcpy(d_src, h + rd.data_offset_in_buf, rd.bytes, cudaMemcpyHostToDevice));
    convert_to_rgb_f32(d_src, info, d_rgb, nullptr, 0);
    CK(cudaGetLastError());
    CK(cudaDeviceSynchronize());
    CK(cudaFree(d_src));
    CK(cudaFreeHost(h));
    return 0;
}

static int write_f32(const fs::path& out, const float* d_buf, size_t n, int w, int h) {
    std::vector<float> buf(n);
    CK(cudaMemcpy(buf.data(), d_buf, n * sizeof(float), cudaMemcpyDeviceToHost));
    FILE* f = fopen(out.string().c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", out.string().c_str()); return 1; }
    fwrite(buf.data(), sizeof(float), n, f);
    fclose(f);
    printf("  wrote %s (%d x %d x 3 float32)\n", out.string().c_str(), h, w);
    return 0;
}

static int cmd_warp(int argc, char** argv) {
    if (argc < 4) return usage();
    fs::path in = argv[2], out = argv[3];
    Similarity T;
    Grid g;
    bool quantize = false, have_rect = false;
    int gpu = 0;
    for (int i = 4; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--quantize") { quantize = true; continue; }
        if (i + 1 >= argc) return usage();
        std::string v = argv[++i];
        if (a == "--z") { auto d = parse_doubles(v); if (d.size() != 2) return usage(); T.zr = d[0]; T.zi = d[1]; }
        else if (a == "--t") { auto d = parse_doubles(v); if (d.size() != 2) return usage(); T.tx = d[0]; T.ty = d[1]; }
        else if (a == "--rect") { auto d = parse_doubles(v); if (d.size() != 4) return usage(); g.x0 = (int)d[0]; g.y0 = (int)d[1]; g.x1 = (int)d[2]; g.y1 = (int)d[3]; have_rect = true; }
        else if (a == "--scale") g.scale = atof(v.c_str());
        else if (a == "--interp") { g.interp = interp_from_name(v.c_str()); if (g.interp < 0) { fprintf(stderr, "--interp: bilinear, bicubic, lanczos3 or lanczos8\n"); return 2; } }
        else if (a == "--gpu") gpu = atoi(v.c_str());
        else return usage();
    }
    if (g.scale != 1.0 && g.scale != 0.5) { fprintf(stderr, "--scale must be 1 or 0.5\n"); return 2; }
    CK(cudaSetDevice(gpu));
    TiffInfo info;
    float* d_rgb = nullptr;
    if (int r = load_frame_to_device(in, info, d_rgb)) return r;
    g.W = (int)info.width;
    g.H = (int)info.height;
    if (!have_rect) { g.x0 = 0; g.y0 = 0; g.x1 = g.W - 1; g.y1 = g.H - 1; }
    float *d_scratch = nullptr, *d_out = nullptr;
    if (g.scale != 1.0) CK(cudaMalloc(&d_scratch, (size_t)g.work_w() * g.work_h() * 3 * sizeof(float)));
    size_t n_out = (size_t)g.out_w() * g.out_h() * 3;
    CK(cudaMalloc(&d_out, n_out * sizeof(float)));
    double M[6];
    affine_for(T, g, M);
    printf("  grid %d x %d at scale %g -> %d x %d; M = [%.9f %.9f %.4f; %.9f %.9f %.4f]; %s positions\n", g.W, g.H, g.scale,
           g.out_w(), g.out_h(), M[0], M[1], M[2], M[3], M[4], M[5], quantize ? "1/32 px (OpenCV)" : "exact");
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    load_aligned(d_rgb, g, T, d_scratch, d_out, quantize, 0);   // warm-up
    CK(cudaEventRecord(e0));
    for (int i = 0; i < 10; ++i) load_aligned(d_rgb, g, T, d_scratch, d_out, quantize, 0);
    CK(cudaEventRecord(e1));
    CK(cudaEventSynchronize(e1));
    CK(cudaGetLastError());
    float ms;
    CK(cudaEventElapsedTime(&ms, e0, e1));
    printf("  load_aligned: %.2f ms per frame (median-ish of 10)\n", ms / 10);
    return write_f32(out, d_out, n_out, g.out_w(), g.out_h());
}

static void print_info(const fs::path& p, const TiffInfo& t) {
    printf("%s\n", p.filename().string().c_str());
    if (!t.ok()) { printf("  unusable: %s\n", t.error.c_str()); return; }
    printf("  %u x %u, %u-bit x %u samples, photometric %u, %s, %s\n", t.width, t.height, t.bits, t.samples,
           t.photometric, t.big_endian ? "big-endian" : "little-endian", t.bigtiff ? "BigTIFF" : "classic");
    printf("  %zu strips, %s, pixel data at %llu, %llu bytes (file %llu)\n", t.strip_offsets.size(),
           t.contiguous ? "contiguous" : "with gaps", (unsigned long long)t.data_offset,
           (unsigned long long)t.data_bytes, (unsigned long long)t.file_size);
    printf("  taken %s\n", t.datetime.empty() ? "(no capture time in the file)" : t.datetime.c_str());
}

static std::vector<int> parse_list(const std::string& s) {
    std::vector<int> v;
    size_t i = 0;
    while (i < s.size()) {
        size_t j = s.find(',', i);
        if (j == std::string::npos) j = s.size();
        if (j > i) v.push_back(atoi(s.substr(i, j - i).c_str()));
        i = j + 1;
    }
    return v;
}

static int cmd_probe(int argc, char** argv) {
    if (argc < 3) return usage();
    auto t0 = std::chrono::steady_clock::now();
    TiffInfo info = tiff_probe(argv[2]);
    double ms_probe = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    print_info(argv[2], info);
    printf("  probe %.1f ms\n", ms_probe);
    if (info.ok() && info.decoded()) {   // the decoded formats' cost: the quick thumbnail (JPEG, raw) and the full decode
        if (info.jpeg || info.raw) {
            std::vector<uint8_t> small;
            int w = 0, h = 0;
            auto t1 = std::chrono::steady_clock::now();
            bool ok = fast_thumbnail(argv[2], info, 144, small, w, h);
            double ms_thumb = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
            printf("  thumbnail %dx%d %s in %.1f ms\n", w, h, ok ? "ok" : "FAILED", ms_thumb);
        }
        std::vector<uint8_t> buf(tiff_buffer_capacity(info.pixel_bytes()) + kReadAlign);
        TiffRead rd = tiff_read_pixels(argv[2], info, buf.data(), buf.size());
        printf("  full decode %s in %.1f ms\n", rd.ok() ? "ok" : rd.error.c_str(), rd.ms);
    }
    return 0;
}

static int cmd_dump(int argc, char** argv) {
    if (argc < 4) return usage();
    fs::path in = argv[2], out = argv[3];
    int gpu = 0;
    for (int i = 4; i + 1 < argc; i += 2)
        if (std::string(argv[i]) == "--gpu") gpu = atoi(argv[i + 1]);
    TiffInfo info = tiff_probe(in);
    print_info(in, info);
    if (!info.ok()) return 1;
    CK(cudaSetDevice(gpu));
    size_t cap = tiff_buffer_capacity(info.pixel_bytes());
    uint8_t* h = nullptr;
    CK(cudaHostAlloc((void**)&h, cap, cudaHostAllocPortable));
    TiffRead rd = tiff_read_pixels(in, info, h, cap);
    if (!rd.ok()) { fprintf(stderr, "read failed: %s\n", rd.error.c_str()); return 1; }
    printf("  read %zu bytes in %.1f ms (%s), pixels at +%zu\n", rd.bytes, rd.ms, rd.unbuffered ? "unbuffered" : "buffered",
           rd.data_offset_in_buf);
    uint8_t* d_src;
    float* d_rgb;
    double* d_sum;
    size_t npx = (size_t)info.width * info.height;
    CK(cudaMalloc(&d_src, rd.bytes));
    CK(cudaMalloc(&d_rgb, npx * 3 * sizeof(float)));
    CK(cudaMalloc(&d_sum, sizeof(double)));
    CK(cudaMemset(d_sum, 0, sizeof(double)));
    CK(cudaMemcpy(d_src, h + rd.data_offset_in_buf, rd.bytes, cudaMemcpyHostToDevice));
    convert_to_rgb_f32(d_src, info, d_rgb, d_sum, 0);
    CK(cudaGetLastError());
    std::vector<float> rgb(npx * 3);
    double sum = 0;
    CK(cudaMemcpy(rgb.data(), d_rgb, rgb.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(&sum, d_sum, sizeof(double), cudaMemcpyDeviceToHost));
    FILE* f = fopen(out.string().c_str(), "wb");
    if (!f) { fprintf(stderr, "cannot write %s\n", out.string().c_str()); return 1; }
    fwrite(rgb.data(), sizeof(float), rgb.size(), f);
    fclose(f);
    printf("  wrote %s (%u x %u x 3 float32), checksum %.6f\n", out.string().c_str(), info.height, info.width, sum);
    return 0;
}

static int cmd_stream(int argc, char** argv) {
    if (argc < 3) return usage();
    fs::path dir = argv[2];
    std::string prefix = "IMG_", sums_path;
    StreamerOptions opt;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--prefix") prefix = v;
        else if (a == "--gpus") opt.devices = parse_list(v);
        else if (a == "--streams") opt.streams_per_gpu = atoi(v.c_str());
        else if (a == "--readers") opt.readers = atoi(v.c_str());
        else if (a == "--pool") opt.pool = atoi(v.c_str());
        else if (a == "--sums") sums_path = v;
        else return usage();
    }
    std::vector<fs::path> paths;
    for (auto& e : fs::directory_iterator(dir)) {
        auto name = e.path().filename().string();
        if (e.is_regular_file() && is_frame_file(e.path()) && name.rfind(prefix, 0) == 0) paths.push_back(e.path());
    }
    std::sort(paths.begin(), paths.end());
    if (paths.empty()) { fprintf(stderr, "no %s* frames in %s\n", prefix.c_str(), dir.string().c_str()); return 1; }
    const int N = (int)paths.size();

    int ndev = 0;
    CK(cudaGetDeviceCount(&ndev));
    std::vector<int> devs = opt.devices;
    if (devs.empty()) for (int i = 0; i < ndev; ++i) devs.push_back(i);
    // largest frame in the set sizes the per-slot float buffers (headers only, cheap)
    size_t slot_px = 0;
    for (auto& p : paths) {
        TiffInfo t = tiff_probe(p);
        if (t.ok()) slot_px = std::max(slot_px, (size_t)t.width * t.height);
    }
    if (!slot_px) { fprintf(stderr, "no readable frames\n"); return 1; }
    // per device: one float frame per stream slot (reused), a per-frame checksum array
    std::vector<std::vector<float*>> d_rgb(ndev);
    std::vector<double*> d_sums(ndev, nullptr);
    for (int d : devs) {
        CK(cudaSetDevice(d));
        d_rgb[d].resize(opt.streams_per_gpu);
        for (auto& p : d_rgb[d]) CK(cudaMalloc(&p, slot_px * 3 * sizeof(float)));
        CK(cudaMalloc(&d_sums[d], N * sizeof(double)));
        CK(cudaMemset(d_sums[d], 0, N * sizeof(double)));
    }

    auto on_frame = [&](const DeviceFrame& f) {
        size_t npx = (size_t)f.info->width * f.info->height;
        if (npx > slot_px) { fprintf(stderr, "frame %d larger than the slot buffers\n", f.k); return; }
        convert_to_rgb_f32(f.d_pixels(), *f.info, d_rgb[f.dev][f.slot], d_sums[f.dev] + f.k, f.stream);
    };

    printf("streaming %d frames from %s on %zu GPU(s), %d streams/GPU, %d readers\n", N, dir.string().c_str(), devs.size(),
           opt.streams_per_gpu, opt.readers);
    StreamerStats st = stream_frames(paths, opt, on_frame);
    for (auto& e : st.errors) fprintf(stderr, "  error: %s\n", e.c_str());
    printf("%d frames, %.2f GB in %.3f s: %.1f frames/s, %.2f GB/s; %d unbuffered; mean read %.1f ms\n", st.frames,
           st.bytes / 1e9, st.seconds, st.frames / st.seconds, st.bytes / st.seconds / 1e9, st.unbuffered,
           st.frames ? st.read_ms_sum / st.frames : 0.0);
    for (size_t i = 0; i < devs.size(); ++i) printf("  GPU %d: %d frames\n", devs[i], st.frames_per_device[i]);

    // merge the per-frame checksums (each frame ran on exactly one device)
    std::vector<double> sums(N, 0.0), part(N);
    for (int d : devs) {
        CK(cudaSetDevice(d));
        CK(cudaMemcpy(part.data(), d_sums[d], N * sizeof(double), cudaMemcpyDeviceToHost));
        for (int k = 0; k < N; ++k) sums[k] += part[k];
        for (auto p : d_rgb[d]) CK(cudaFree(p));
        CK(cudaFree(d_sums[d]));
    }
    if (!sums_path.empty()) {
        FILE* f = fopen(sums_path.c_str(), "w");
        if (f) {
            for (int k = 0; k < N; ++k) fprintf(f, "%s %.6f\n", paths[k].filename().string().c_str(), sums[k]);
            fclose(f);
            printf("  checksums -> %s\n", sums_path.c_str());
        }
    }
    return st.errors.empty() ? 0 : 1;
}

template <class T>
static bool write_raw(const fs::path& p, const T* data, size_t n) {
    FILE* f = fopen(p.string().c_str(), "wb");
    if (!f) return false;
    size_t m = fwrite(data, sizeof(T), n, f);
    fclose(f);
    return m == n;
}

static int cmd_fold(int argc, char** argv) {
    if (argc < 3) return usage();
    Pass1Options po;
    po.list = argv[2];
    std::string out;
    po.opt.streams_per_gpu = 2;
    bool have_rect = false, use_cache = false;
    Grid& g = po.g;
    for (int i = 3; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--volume") { po.volume = true; continue; }
        if (i + 1 >= argc) return usage();
        std::string v = argv[++i];
        if (a == "--rect") { auto d = parse_doubles(v); if (d.size() != 4) return usage(); g.x0 = (int)d[0]; g.y0 = (int)d[1]; g.x1 = (int)d[2]; g.y1 = (int)d[3]; have_rect = true; }
        else if (a == "--out") out = v;
        else if (a == "--scale") g.scale = atof(v.c_str());
        else if (a == "--interp") { g.interp = interp_from_name(v.c_str()); if (g.interp < 0) { fprintf(stderr, "--interp: bilinear, bicubic, lanczos3 or lanczos8\n"); return 2; } }
        else if (a == "--radius-px") po.radius_px = atof(v.c_str());
        else if (a == "--c-radius") po.c_radius_px = atof(v.c_str());
        else if (a == "--b-radius") po.b_radius_px = atof(v.c_str());
        else if (a == "--power") po.power = atof(v.c_str());
        else if (a == "--frames") po.frames_sel = parse_list(v);
        else if (a == "--gpus") po.opt.devices = parse_list(v);
        else if (a == "--streams") po.opt.streams_per_gpu = atoi(v.c_str());
        else if (a == "--readers") po.opt.readers = atoi(v.c_str());
        else if (a == "--depth-fraction") po.depth_fraction = atof(v.c_str());
        else if (a == "--depth-fm-px") po.depth_fm_px = atof(v.c_str());
        else if (a == "--vol-agg-px") po.vol_agg_px = atof(v.c_str());
        else if (a == "--cache") use_cache = atoi(v.c_str()) != 0;
        else return usage();
    }
    if (out.empty() || !have_rect) return usage();
    po.host_state = true;   // the validation reads the merged state from disk
    std::unique_ptr<FrameCache> cache;   // --cache 1: the frames pinned in host memory, as the stack does (reproducibility checks)
    if (use_cache) { cache = std::make_unique<FrameCache>(); po.opt.cache = cache.get(); }
    Pass1 P;
    if (int r = run_pass1(po, P)) return r;
    P.dst.free();
    if (!write_state(P.merged, out)) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
    printf("  merged state (%d frames) -> %s\n", P.merged.count, out.c_str());
    if (po.volume) {
        fs::path od(out);
        const auto& vp = P.vp;
        bool okw = write_raw(od / "guide.f32", P.guide.data(), P.guide.size()) && write_raw(od / "guide_d.f32", P.ga.data(), P.ga.size()) &&
                   write_raw(od / "vol_fm.f16", P.fm_all.data(), P.fm_all.size()) && write_raw(od / "vol_lum.f16", P.lum_all.data(), P.lum_all.size()) &&
                   write_raw(od / "vol_V.f32", P.V_all.data(), P.V_all.size());
        FILE* mf = fopen((od / "volume.txt").string().c_str(), "w");
        if (mf) {
            fprintf(mf, "dw %d\ndh %d\nK %d\nslices %d\nfm_radius %.6g\nagg_r %d\nagg_eps %.6g\nlayout plane-major (K, dh, dw)\n", vp.dw, vp.dh,
                    (int)P.paths.size(), P.slices, vp.fm_radius, vp.agg_r, vp.agg_eps);
            fclose(mf);
        }
        if (!okw) { fprintf(stderr, "cannot write the volume files\n"); return 1; }
        printf("  volume: %d slices of %dx%d, fm sigma %.2f, aggregation r=%d; guide + aggregation %.2f s -> %s\n", P.slices, vp.dw, vp.dh,
               vp.fm_radius, vp.agg_r, P.vol_seconds, out.c_str());
    }
    return P.st.errors.empty() ? 0 : 1;
}

// ----------------------------------------------------------------------------- depth (SGM)

static std::map<std::string, std::string> read_kv(const fs::path& p) {
    std::map<std::string, std::string> m;
    FILE* f = fopen(p.string().c_str(), "r");
    if (!f) return m;
    char line[512];
    while (fgets(line, sizeof line, f)) {
        std::string s(line);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
        size_t sp = s.find(' ');
        if (sp != std::string::npos) m[s.substr(0, sp)] = s.substr(sp + 1);
    }
    fclose(f);
    return m;
}

template <class T>
static bool read_raw(const fs::path& p, std::vector<T>& v, size_t n) {
    v.resize(n);
    FILE* f = fopen(p.string().c_str(), "rb");
    if (!f) return false;
    size_t m = fread(v.data(), sizeof(T), n, f);
    fclose(f);
    return m == n;
}

static int cmd_depth(int argc, char** argv) {
    if (argc < 3) return usage();
    fs::path vd = argv[2];
    std::string out;
    int gpu = 0;
    std::vector<int> crop;
    DepthParams dp;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") out = v;
        else if (a == "--gpu") gpu = atoi(v.c_str());
        else if (a == "--crop") crop = parse_list(v);
        else if (a == "--dirs") dp.dirs = atoi(v.c_str());
        else return usage();
    }
    if (out.empty()) return usage();
    auto vm = read_kv(vd / "volume.txt"), mm = read_kv(vd / "manifest.txt");
    if (vm.empty() || mm.empty()) { fprintf(stderr, "no volume.txt / manifest.txt in %s\n", vd.string().c_str()); return 1; }
    int dw = atoi(vm["dw"].c_str()), dh = atoi(vm["dh"].c_str()), K = atoi(vm["K"].c_str());
    int ow = atoi(mm["w"].c_str()), oh = atoi(mm["h"].c_str());
    // the two text files are not trusted: sizes an image can have, and as many layers as the depth pass takes
    if (dw < 1 || dh < 1 || ow < 1 || oh < 1 || dw > (1 << 20) || dh > (1 << 20) || ow > (1 << 20) || oh > (1 << 20) || K < 1 || K > 512) {
        fprintf(stderr, "volume.txt / manifest.txt give unusable sizes (%d x %d x %d, output %d x %d)\n", dw, dh, K, ow, oh);
        return 1;
    }
    size_t nd = (size_t)dw * dh, no = (size_t)ow * oh;
    std::vector<float> V, guide, ga;
    std::vector<uint16_t> Lv;
    if (!read_raw(vd / "vol_V.f32", V, nd * K) || !read_raw(vd / "vol_lum.f16", Lv, nd * K) || !read_raw(vd / "guide.f32", guide, no) ||
        !read_raw(vd / "guide_d.f32", ga, nd)) { fprintf(stderr, "cannot read the volume files\n"); return 1; }
    if (!crop.empty()) {   // crop at the depth res; the output grid is an integer multiple
        if (crop.size() != 4) return usage();
        if (ow % dw != 0 || oh % dh != 0) { fprintf(stderr, "--crop needs an integer output/depth ratio (%d/%d, %d/%d)\n", ow, dw, oh, dh); return 1; }
        int sx = ow / dw, sy = oh / dh, x0 = crop[0], y0 = crop[1], cw = crop[2], ch = crop[3];
        if (x0 < 0 || y0 < 0 || cw < 1 || ch < 1 || x0 > dw - cw || y0 > dh - ch) {
            fprintf(stderr, "--crop %d,%d,%d,%d is not inside the depth map (%d x %d)\n", x0, y0, cw, ch, dw, dh);
            return 1;
        }
        std::vector<float> V2((size_t)cw * ch * K), ga2((size_t)cw * ch), g2((size_t)cw * sx * ch * sy);
        std::vector<uint16_t> L2((size_t)cw * ch * K);
        for (int k = 0; k < K; ++k)
            for (int y = 0; y < ch; ++y) {
                memcpy(&V2[((size_t)k * ch + y) * cw], &V[((size_t)k * dh + y0 + y) * dw + x0], cw * sizeof(float));
                memcpy(&L2[((size_t)k * ch + y) * cw], &Lv[((size_t)k * dh + y0 + y) * dw + x0], cw * sizeof(uint16_t));
            }
        for (int y = 0; y < ch; ++y) memcpy(&ga2[(size_t)y * cw], &ga[(size_t)(y0 + y) * dw + x0], cw * sizeof(float));
        for (int y = 0; y < ch * sy; ++y) memcpy(&g2[(size_t)y * cw * sx], &guide[(size_t)(y0 * sy + y) * ow + x0 * sx], cw * sx * sizeof(float));
        V.swap(V2); Lv.swap(L2); ga.swap(ga2); guide.swap(g2);
        dw = cw; dh = ch; ow = cw * sx; oh = ch * sy;
        nd = (size_t)dw * dh; no = (size_t)ow * oh;
    }
    CK(cudaSetDevice(gpu));
    cudaStream_t s;
    CK(cudaStreamCreate(&s));
    float *d_planes, *d_V, *d_guide, *d_ga;
    CK(cudaMalloc(&d_planes, nd * K * sizeof(float)));
    CK(cudaMalloc(&d_V, nd * K * sizeof(float)));
    CK(cudaMalloc(&d_guide, no * sizeof(float)));
    CK(cudaMalloc(&d_ga, nd * sizeof(float)));
    auto t0 = std::chrono::steady_clock::now();
    CK(cudaMemcpy(d_planes, V.data(), nd * K * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_guide, guide.data(), no * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ga, ga.data(), nd * sizeof(float), cudaMemcpyHostToDevice));
    planes_to_kfastest_f32(d_planes, d_V, dw, dh, K, s);
    CK(cudaStreamSynchronize(s));
    cudaFree(d_planes);
    double ms_up = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    printf("depth: volume %dx%dx%d -> output %dx%d on GPU %d (upload + layout %.0f ms; the luma volume streams from the host)\n", dw, dh, K, ow, oh, gpu, ms_up);
    DepthResult R = depth_from_volume(d_V, Lv.data(), d_guide, d_ga, dw, dh, K, ow, oh, dp, s);
    printf("  cost %.0f ms, SGM (%d dirs) %.0f ms, upsample + guided filter + median %.0f ms; end-peaked %.1f%% of pixels\n",
           R.ms_cost, dp.dirs, R.ms_sgm, R.ms_post, 100 * R.end_fraction);
    fs::create_directories(out);
    fs::path od(out);
    bool okw = write_raw(od / "depth_s.f32", R.depth_s.data(), R.depth_s.size()) && write_raw(od / "conf.f32", R.conf.data(), R.conf.size()) &&
               write_raw(od / "spill.f32", R.spill.data(), R.spill.size()) && write_raw(od / "depth_d.f32", R.depth_d.data(), R.depth_d.size());
    FILE* mf = fopen((od / "depth.txt").string().c_str(), "w");
    if (mf) {
        fprintf(mf, "dw %d\ndh %d\nK %d\now %d\noh %d\ndirs %d\nend_fraction %.6f\nms_cost %.1f\nms_sgm %.1f\nms_post %.1f\n", dw, dh, K, ow, oh,
                dp.dirs, R.end_fraction, R.ms_cost, R.ms_sgm, R.ms_post);
        fclose(mf);
    }
    cudaFree(d_V); cudaFree(d_guide); cudaFree(d_ga);
    cudaStreamDestroy(s);
    if (!okw) { fprintf(stderr, "cannot write %s\n", out.c_str()); return 1; }
    printf("  -> %s\n", out.c_str());
    return 0;
}

static int cmd_stack(int argc, char** argv) {
    if (argc < 3) return usage();
    StackOptions so;
    so.po.list = argv[2];
    so.po.opt.streams_per_gpu = 2;
    bool have_rect = false;
    Grid& g = so.po.g;
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--rect") { auto d = parse_doubles(v); if (d.size() != 4) return usage(); g.x0 = (int)d[0]; g.y0 = (int)d[1]; g.x1 = (int)d[2]; g.y1 = (int)d[3]; have_rect = true; }
        else if (a == "--out") so.out = v;
        else if (!parse_stack_option(a, v, so)) return usage();
    }
    if (so.out.empty() || !have_rect) return usage();
    return run_stack(so);
}

// ----------------------------------------------------------------------------- sweep: one pass 1, many B's

#include <fstream>
#include <sstream>

// The grid file: one line per set of alternatives, "--opt v1,v2 --opt2 v3" expands to every combination; a line
// "base" is the base options alone; # starts a comment. Variants are named from their options ("sgm-p1-0.06_dark-prior-0").
static std::vector<SweepVariant> read_grid(const fs::path& file) {
    std::ifstream in(file);
    if (!in) throw std::runtime_error("cannot read the grid file " + file.string());
    std::vector<SweepVariant> all;
    std::string line;
    int lineno = 0;
    while (std::getline(in, line)) {
        ++lineno;
        if (size_t h = line.find('#'); h != std::string::npos) line = line.substr(0, h);
        std::istringstream ss(line);
        std::string a, v;
        std::vector<std::pair<std::string, std::vector<std::string>>> opts;
        while (ss >> a) {
            if (a == "base" && opts.empty()) { all.push_back({"base", {}}); break; }
            if (a.rfind("--", 0) != 0) throw std::runtime_error("grid line " + std::to_string(lineno) + ": expected an option, got " + a);
            if (!(ss >> v)) throw std::runtime_error("grid line " + std::to_string(lineno) + ": " + a + " has no value");
            std::vector<std::string> vals;
            std::istringstream vs(v);
            for (std::string x; std::getline(vs, x, ',');) if (!x.empty()) vals.push_back(x);
            if (vals.empty()) throw std::runtime_error("grid line " + std::to_string(lineno) + ": " + a + " has no value");
            opts.push_back({a, vals});
        }
        if (opts.empty()) continue;
        std::vector<SweepVariant> vars(1);   // the cartesian product of the line's lists
        for (auto& [opt, vals] : opts) {
            std::vector<SweepVariant> next;
            for (auto& b : vars)
                for (auto& val : vals) { SweepVariant s = b; s.options.push_back({opt, val}); next.push_back(s); }
            vars.swap(next);
        }
        for (auto& s : vars) {
            // (the name becomes a folder's name: only letters, digits, '.', '-', '+' and '_' of the file's text go into it)
            for (auto& [opt, val] : s.options) s.name += (s.name.empty() ? "" : "_") + opt.substr(2) + "-" + val;
            for (char& c : s.name) if (!(isalnum((unsigned char)c) || c == '.' || c == '-' || c == '+' || c == '_')) c = '_';
            all.push_back(s);
        }
    }
    return all;
}

static int cmd_sweep(int argc, char** argv) {
    if (argc < 3) return usage();
    StackOptions so;
    so.po.list = argv[2];
    so.po.opt.streams_per_gpu = 2;
    so.outputs = {"B"};
    bool have_rect = false;
    std::string out, grid;
    Grid& g = so.po.g;
    int i = 3;
    for (; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--rect") { auto d = parse_doubles(v); if (d.size() != 4) return usage(); g.x0 = (int)d[0]; g.y0 = (int)d[1]; g.x1 = (int)d[2]; g.y1 = (int)d[3]; have_rect = true; }
        else if (a == "--out") out = v;
        else if (a == "--grid") grid = v;
        else if (parse_stack_option(a, v, so)) so.note += (so.note.empty() ? "" : " ") + a + " " + v;   // the base, for sweep.json
        else return usage();
    }
    if (i < argc) { fprintf(stderr, "option %s has no value\n", argv[i]); return usage(); }
    if (out.empty() || grid.empty() || !have_rect) return usage();
    std::vector<SweepVariant> variants = read_grid(grid);
    if (variants.empty()) { fprintf(stderr, "the grid file has no variants\n"); return 2; }
    return run_sweep(so, variants, out);
}

static int cmd_align(int argc, char** argv) {
    if (argc < 3) return usage();
    AlignOptions ao;
    ao.dir = argv[2];
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") ao.out = v;
        else if (!parse_align_option(a, v, ao)) return usage();
    }
    if (ao.out.empty()) return usage();
    AlignOut A;
    if (int r = run_align(ao, A)) return r;
    if (!ao.pairs_sel.empty()) return 0;
    write_report(ao, A, ao.out);
    return 0;
}

// alignmemo DIR --out OUT [--drop 5,17,100] [align options]: the alignment's memo against fresh alignments. The whole
// stack twice with one memo (the second run must give the first's report), then the stack without the dropped frames
// with the memo and without it (the two reports must be equal). OUT gets sharp.txt: each frame's sharpness.
static int cmd_alignmemo(int argc, char** argv) {
    if (argc < 3) return usage();
    AlignOptions ao;
    ao.dir = argv[2];
    std::vector<int> drop;
    double cancel_after = 0;   // > 0: the first run is cancelled after that many seconds, then run again (the memo must come to no harm)
    for (int i = 3; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") ao.out = v;
        else if (a == "--dust-map") {
            auto fix = std::make_shared<DustFix>();
            std::string why;
            if (!build_dust_fix(v, *fix, &why)) { fprintf(stderr, "dust map: %s\n", why.c_str()); return 1; }
            printf("dust map: %d spots, %zu pixels\n", fix->spots, fix->px.size());
            ao.dust = fix;
        }
        else if (a == "--cancel-after") cancel_after = atof(v.c_str());
        else if (a == "--drop") { for (size_t p = 0; p < v.size();) { size_t q = v.find(',', p); if (q == std::string::npos) q = v.size(); drop.push_back(atoi(v.substr(p, q - p).c_str())); p = q + 1; } }
        else if (!parse_align_option(a, v, ao)) return usage();
    }
    if (ao.out.empty()) return usage();
    ao.pairs_sel.clear();
    // (the sharpness is a sum the GPU adds up in arrival order: equal to the last digits, not to the bit)
    auto same_sharp = [](const AlignOut& a, const AlignOut& b) {
        if (a.sharp.size() != b.sharp.size()) return false;
        for (size_t k = 0; k < a.sharp.size(); ++k) if (std::abs(a.sharp[k] - b.sharp[k]) > 1e-6 * std::max(a.sharp[k], b.sharp[k])) return false;
        return true;
    };
    auto same = [same_sharp](const AlignOptions& o, const AlignOut& a, const AlignOut& b) {
        return same_sharp(a, b) && report_json(o, a) == report_json(o, b) && a.rs_dx == b.rs_dx && a.rs_dy == b.rs_dy && a.row_gain == b.row_gain && a.band_pct == b.band_pct &&
               a.T.size() == b.T.size() && (a.T.empty() || memcmp(a.T.data(), b.T.data(), a.T.size() * sizeof(a.T[0])) == 0) && memcmp(a.rect, b.rect, sizeof a.rect) == 0 &&
               (!a.dust) == (!b.dust) && (!a.dust || (a.dust->idx == b.dust->idx && a.dust->gain == b.dust->gain && a.dust->heal == b.dust->heal && a.dust->heal_w == b.dust->heal_w &&
                                                      a.dust->fill == b.dust->fill && a.dust->fill_w == b.dust->fill_w && a.dust->deepest == b.dust->deepest));
    };
    auto timed = [](AlignOptions& o, AlignOut& A, const char* what) {
        auto t0 = std::chrono::steady_clock::now();
        int r = run_align(o, A);
        printf("== %s: %.2f s (%d frames, %d frames and %d pairs from the memo), rc %d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
               (int)A.paths.size(), A.memo_frames, A.memo_pairs, r);
        return r;
    };
    AlignMemo memo;
    AlignOut A1, A1b, A2, A3;
    if (cancel_after > 0) {   // a run that is cancelled part-way, with the memo: what it leaves there must be whole
        std::atomic<bool> stop{false};
        AlignOptions oc = ao;
        oc.memo = &memo;
        oc.hooks.cancel = &stop;
        std::thread th([&] { std::this_thread::sleep_for(std::chrono::milliseconds((int)(cancel_after * 1000))); stop.store(true); });
        AlignOut Ac;
        auto t0 = std::chrono::steady_clock::now();
        const int r = run_align(oc, Ac);
        th.join();
        printf("== cancelled after %.1f s: rc %d after %.2f s; the memo holds %zu frames, %zu pairs\n", cancel_after, r,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), memo.frames.size(), memo.pairs.size());
    }
    AlignOptions o1 = ao;
    o1.memo = &memo;
    if (int r = timed(o1, A1, cancel_after > 0 ? "the whole stack, after the cancelled run" : "the whole stack, memo empty")) return r;
    if (cancel_after > 0) {   // ... against a run that never saw a memo
        AlignOptions of = ao;
        of.paths = A1.paths;
        AlignOut Af;
        if (int r = timed(of, Af, "the whole stack, fresh")) return r;
        const bool okc = same(of, A1, Af);
        printf("== after the cancelled run against fresh: %s\n", okc ? "EQUAL" : "DIFFERENT");
        if (!okc) return 5;
    }
    AlignOptions o1b = ao;
    o1b.memo = &memo;
    o1b.paths = A1.paths;
    if (int r = timed(o1b, A1b, "the whole stack again, with the memo")) return r;
    o1.paths = A1.paths;   // (the report names the frames it was given)
    bool ok = same(o1b, A1, A1b);
    printf("== again against the first: %s\n", ok ? "EQUAL" : "DIFFERENT");
    fs::create_directories(ao.out);
    if (FILE* sf = fopen((fs::path(ao.out) / "sharp.txt").string().c_str(), "w")) {
        for (size_t k = 0; k < A1.sharp.size(); ++k) fprintf(sf, "%s %.9g\n", A1.paths[k].filename().string().c_str(), A1.sharp[k]);
        fclose(sf);
    }
    write_report(o1b, A1b, ao.out);
    if (!drop.empty()) {
        std::vector<fs::path> kept;
        for (int k = 0; k < (int)A1.paths.size(); ++k) if (std::find(drop.begin(), drop.end(), k) == drop.end()) kept.push_back(A1.paths[k]);
        AlignOptions o2 = ao, o3 = ao;
        o2.memo = &memo;
        o2.paths = o3.paths = kept;
        if (int r = timed(o2, A2, "without the dropped frames, with the memo")) return r;
        if (int r = timed(o3, A3, "without the dropped frames, fresh")) return r;
        const bool ok2 = same(o3, A2, A3);
        printf("== with the memo against fresh: %s\n", ok2 ? "EQUAL" : "DIFFERENT");
        ok = ok && ok2;
    }
    return ok ? 0 : 5;
}

// ----------------------------------------------------------------------------- run: folder in, stack out

static int cmd_run(int argc, char** argv) {
    if (argc < 3) return usage();
    // one folder, or several to render one after the other with the same options (a batch)
    std::vector<fs::path> dirs;
    int i = 2;
    for (; i < argc && std::string(argv[i]).rfind("--", 0) != 0; ++i) dirs.push_back(argv[i]);
    if (dirs.empty()) return usage();
    JobOptions jo;
    jo.stack.po.opt.streams_per_gpu = 2;
    std::string dust_map;
    float dust_darker = 0.03f;
    int dust_margin = 9;
    for (; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") jo.out = v;
        // a photograph of a white background: its dust is taken out of every frame (dust.h). --dust-darker P: a pixel of
        // the map counts as dust when it is P % darker than its surroundings (3); --dust-margin N: the correction's reach
        // around it in px (9)
        else if (a == "--dust-map") dust_map = v;
        else if (a == "--dust-darker") dust_darker = (float)(atof(v.c_str()) / 100.0);
        else if (a == "--dust-margin") dust_margin = atoi(v.c_str());
        else if (parse_align_option(a, v, jo.align)) continue;
        else if (parse_stack_option(a, v, jo.stack)) continue;
        else return usage();
    }
    if (i < argc) { fprintf(stderr, "option %s has no value\n", argv[i]); return usage(); }
    if (!dust_map.empty()) {
        auto fix = std::make_shared<DustFix>();
        std::string why;
        if (!build_dust_fix(dust_map, *fix, &why, dust_darker, dust_margin)) { fprintf(stderr, "%s\n", why.c_str()); return 1; }
        jo.dust = fix;
    }
    // developer aid: STACKER_BALLAST_GB=N holds N GB of every GPU for the length of the run, to see how a job goes on
    // a card with that much less memory (a 12 GB card with 6 held stands in for a 6 GB one)
    struct Ballast { std::vector<std::pair<int, void*>> held; ~Ballast() { for (auto& h : held) { cudaSetDevice(h.first); cudaFree(h.second); } } } ballast;
    if (const char* b = stackcore::test_env("STACKER_BALLAST_GB")) {
        int n = 0;
        cudaGetDeviceCount(&n);
        for (int d = 0; d < n; ++d) {
            void* p = nullptr;
            size_t fr = 0, tot = 0;
            if (cudaSetDevice(d) == cudaSuccess && cudaMalloc(&p, (size_t)(atof(b) * 1073741824.0)) == cudaSuccess) ballast.held.push_back({d, p});
            cudaGetLastError();
            cudaMemGetInfo(&fr, &tot);
            printf("ballast: GPU %d has %.2f of %.2f GB free\n", d, fr / 1e9, tot / 1e9);
        }
    }
    if (dirs.size() == 1) {
        jo.align.dir = dirs[0];
        AlignOut A;
        const int rc = run_job(jo, A, Hooks{});
        if (rc != 0) {   // the cause the engine noted, as the window would word it
            static const char* kinds[] = {"", "the PC's memory ran out", "the GPU driver failed", "a frame could not be read", "the outputs could not be written",
                                          "the frames could not be aligned", "too many frames", "another error"};
            FailInfo f = take_fail();
            if (rc == 4 && f.kind == Fail::None) printf("run failed (code 4): the GPU memory ran out, in strips and at 1/4 depth resolution too\n");
            else printf("run failed (code %d)%s%s%s%s\n", rc, f.kind != Fail::None ? ": " : "", kinds[(int)f.kind], f.detail.empty() ? "" : ": ", f.detail.c_str());
        }
        return rc;
    }
    // each folder's outputs in its own place: <folder>_stacker by default, --out DIR\<folder name> when --out is given
    int worst = 0, done = 0;
    std::vector<std::string> failed;
    for (const fs::path& d : dirs) {
        JobOptions j = jo;
        j.align.dir = d;
        fs::path leaf = d.filename().empty() ? d.parent_path().filename() : d.filename();
        if (!jo.out.empty()) j.out = (fs::path(jo.out) / leaf).string();
        printf("\n=== batch %d of %zu: %s\n", done + (int)failed.size() + 1, dirs.size(), d.string().c_str());
        int rc = 1;
        try { AlignOut A; rc = run_job(j, A, Hooks{}); }
        catch (const std::exception& e) { fprintf(stderr, "  failed: %s\n", e.what()); }
        if (rc == 0) ++done;
        else { failed.push_back(d.string()); worst = std::max(worst, rc); }
    }
    printf("\nbatch: %d of %zu folders rendered\n", done, dirs.size());
    for (auto& f : failed) printf("  failed: %s\n", f.c_str());
    return worst;
}

// ----------------------------------------------------------------------------- region: a render, then parts of it again

// stackcli region DIR --out DIR --region X0,Y0,X1,Y1 [--region ...] [--output B] [--grid GRID.txt] [--margin 512] [run's options]
// Renders DIR as `run` does, then renders each region (output px of that render, inclusive) of --output again through run_region:
// once with the render's own settings ("same": how far a region is from the render it came from) and once per
// variant of the grid file (the sweep's format). Writes region<N>_render.tif (the render's pixels of the tile) and
// region<N>_<variant>.tif into --out, and prints each one's difference from the render.
static int cmd_region(int argc, char** argv) {
    if (argc < 3) return usage();
    JobOptions jo;
    jo.align.dir = argv[2];
    jo.stack.po.opt.streams_per_gpu = 2;
    std::vector<std::vector<double>> regions;
    std::string grid, output = "B", dust_map;
    float dust_darker = 0.03f;
    int dust_margin = 9;
    double margin = 512;
    int i = 3;
    for (; i + 1 < argc; i += 2) {
        std::string a = argv[i], v = argv[i + 1];
        if (a == "--out") jo.out = v;
        else if (a == "--output") output = v;
        else if (a == "--region") { auto d = parse_doubles(v); if (d.size() != 4) return usage(); regions.push_back(d); }
        else if (a == "--grid") grid = v;
        else if (a == "--margin") margin = atof(v.c_str());
        else if (a == "--dust-map") dust_map = v;   // as run's
        else if (a == "--dust-darker") dust_darker = (float)(atof(v.c_str()) / 100.0);
        else if (a == "--dust-margin") dust_margin = atoi(v.c_str());
        else if (parse_align_option(a, v, jo.align)) continue;
        else if (parse_stack_option(a, v, jo.stack)) continue;
        else { fprintf(stderr, "unknown option %s\n", a.c_str()); return 2; }
    }
    if (i < argc) { fprintf(stderr, "option %s has no value\n", argv[i]); return usage(); }
    if (jo.out.empty() || regions.empty()) return usage();
    if (!dust_map.empty()) {
        auto fix = std::make_shared<DustFix>();
        std::string why;
        if (!build_dust_fix(dust_map, *fix, &why, dust_darker, dust_margin)) { fprintf(stderr, "%s\n", why.c_str()); return 1; }
        jo.dust = fix;
    }
    std::vector<SweepVariant> variants;
    variants.push_back({"same", {}});
    if (!grid.empty())
        for (auto& v : read_grid(grid)) if (v.name != "base") variants.push_back(v);

    FrameCache cache;   // the frames stay resident from the render to the regions, as in the window
    jo.cache = &cache;
    StackOptions::Result whole;
    jo.stack.result = &whole;
    if (std::find(jo.stack.outputs.begin(), jo.stack.outputs.end(), output) == jo.stack.outputs.end()) jo.stack.outputs.push_back(output);
    AlignOut A;
    if (int rc = run_job(jo, A, Hooks{})) { printf("region: the render failed (code %d)\n", rc); return rc; }
    const size_t jb = std::find(whole.names.begin(), whole.names.end(), output) - whole.names.begin();
    if (jb >= whole.names.size()) { printf("region: the render has no %s\n", output.c_str()); return 1; }
    const std::vector<float>& B = whole.images[jb];
    const Grid g = jo.stack.po.g;
    printf("region: the render is %d x %d; noise floor %.4f, flat thresholds %.4g .. %.4g, %d levels\n", whole.w, whole.h, whole.depth_floor,
           whole.flat_lo, whole.flat_hi, whole.levels);

    std::vector<RegionTile> tiles;
    for (auto& r : regions) {   // output px -> sensor px
        RegionTile t;
        t.x0 = g.x0 + (int)std::floor(r[0] / g.scale); t.y0 = g.y0 + (int)std::floor(r[1] / g.scale);
        t.x1 = g.x0 + (int)std::ceil((r[2] + 1) / g.scale) - 1; t.y1 = g.y0 + (int)std::ceil((r[3] + 1) / g.scale) - 1;
        t.output = output;
        t.variants = variants;
        tiles.push_back(std::move(t));
    }
    jo.stack.result = nullptr;
    const int rc = run_region(jo.stack, whole, tiles, margin);
    if (rc == 3) return rc;

    fs::path od(jo.out);
    for (size_t ti = 0; ti < tiles.size(); ++ti) {
        const RegionTile& t = tiles[ti];
        if (t.w <= 0 || t.h <= 0) { printf("region %zu: not rendered\n", ti + 1); continue; }
        const auto& r = regions[ti];
        printf("region %zu: tile %d x %d at output px %d,%d (asked for %g,%g .. %g,%g)\n", ti + 1, t.w, t.h, t.ox, t.oy, r[0], r[1], r[2], r[3]);
        std::vector<float> crop((size_t)t.w * t.h * 3);
        for (int y = 0; y < t.h; ++y) memcpy(crop.data() + (size_t)y * t.w * 3, B.data() + ((size_t)(t.oy + y) * whole.w + t.ox) * 3, (size_t)t.w * 3 * sizeof(float));
        std::string why;
        const std::string stem = "region" + std::to_string(ti + 1) + "_";
        if (!write_tiff_rgb16((od / (stem + "render.tif")).string(), crop, t.w, t.h, whole.icc, &why)) printf("  cannot write the render's crop: %s\n", why.c_str());
        for (auto& o : t.out) {
            if (o.rc != 0) { printf("  %-28s failed (code %d)\n", o.name.c_str(), o.rc); continue; }
            // the difference from the render, over the whole tile and inside the rectangle asked for (the part a patch uses)
            auto stats = [&](int ax0, int ay0, int ax1, int ay1) {
                double sum = 0, mx = 0;
                size_t n = 0, over16 = 0, over8 = 0;
                for (int y = std::max(0, ay0); y <= std::min(t.h - 1, ay1); ++y)
                    for (int x = std::max(0, ax0); x <= std::min(t.w - 1, ax1); ++x, ++n) {
                        double d = 0;
                        for (int c = 0; c < 3; ++c) d = std::max(d, (double)std::fabs(o.b[((size_t)y * t.w + x) * 3 + c] - crop[((size_t)y * t.w + x) * 3 + c]));
                        sum += d; mx = std::max(mx, d);
                        if (d > 0.5 / 65535) ++over16;
                        if (d > 1.0 / 255) ++over8;
                    }
                printf("%.3f %% of pixels differ at 16 bits, %.3f %% by more than 1/255; mean %.5f, largest %.4f", n ? 100.0 * over16 / n : 0.0,
                       n ? 100.0 * over8 / n : 0.0, n ? sum / n : 0.0, mx);
            };
            printf("  %-28s tile: ", o.name.c_str());
            stats(0, 0, t.w - 1, t.h - 1);
            printf("\n  %-28s asked: ", "");
            stats((int)r[0] - t.ox, (int)r[1] - t.oy, (int)r[2] - t.ox, (int)r[3] - t.oy);
            printf("\n");
            if (!write_tiff_rgb16((od / (stem + o.name + ".tif")).string(), o.b, t.w, t.h, whole.icc, &why)) printf("  cannot write %s: %s\n", o.name.c_str(), why.c_str());
        }
    }
    return rc;
}

int main(int argc, char** argv) {
    if (argc < 2) return usage();
    std::string cmd = argv[1];
    if (cmd == "--version" || cmd == "-v") { printf("xLamina %s\n", XLAMINA_VERSION); return 0; }
    // the developer commands: an error in one ends it with its text, as in the commands below
    const std::pair<const char*, int (*)(int, char**)> dev[] = {{"probe", cmd_probe}, {"dump", cmd_dump}, {"stream", cmd_stream},
                                                                {"warp", cmd_warp}, {"fold", cmd_fold}, {"depth", cmd_depth}};
    for (const auto& [name, run] : dev)
        if (cmd == name) {
            try { return run(argc, argv); }
            catch (const std::exception& e) { fprintf(stderr, "%s failed: %s\n", name, e.what()); return 1; }
        }
    if (cmd == "stack") {
        try { return cmd_stack(argc, argv); }
        catch (const std::exception& e) { fprintf(stderr, "stack failed: %s\n", e.what()); return 1; }
    }
    if (cmd == "sweep") {
        try { return cmd_sweep(argc, argv); }
        catch (const std::exception& e) { fprintf(stderr, "sweep failed: %s\n", e.what()); return 1; }
    }
    if (cmd == "align") {
        try { return cmd_align(argc, argv); }
        catch (const std::exception& e) { fprintf(stderr, "align failed: %s\n", e.what()); return 1; }
    }
#ifdef XLAMINA_TEST_HOOKS
    if (cmd == "alignmemo") {
        try { return cmd_alignmemo(argc, argv); }
        catch (const std::exception& e) { fprintf(stderr, "alignmemo failed: %s\n", e.what()); return 1; }
    }
#endif
    if (cmd == "region") {
        try { return cmd_region(argc, argv); }
        catch (const std::exception& e) { fprintf(stderr, "region failed: %s\n", e.what()); return 1; }
    }
    if (cmd == "run") {
        try { return cmd_run(argc, argv); }
        catch (const std::exception& e) { fprintf(stderr, "run failed: %s\n", e.what()); return 1; }
    }
    return usage();
}
