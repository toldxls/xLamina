// xLamina's automated tests: tools\test.cmd builds and runs them.
//
//   xltest [--no-gpu] [--ref FILE] [--update] [--keep] [--verbose]
//
// 1 The frame flags (frame_flags.h), on made-up positions, and where a render may write (sources.h). No GPU.
// 2 A whole job on a stack this program makes: 24 frames of a textured scene with a slope and a raised disc, each
//   focused at another depth and shifted by a known amount, one frame jumped sideways and back, one blurred. The
//   alignment must find the shifts, the outputs must come close to the scene in focus everywhere and beat any single
//   frame, two renders must give the same bytes, the kept alignment (Check frames) must equal a fresh one, and the
//   flags must name the two frames. The outputs' hashes are compared with FILE (tests\reference.txt): a difference
//   means the render changed. When that is intended, --update writes the new hashes.
//
// --no-gpu runs part 1 only (the build check on GitHub has no GPU). --keep leaves the frames and outputs in the
// temporary folder, whose path is printed.
#include "stackcore/frame_flags.h"
#include "stackcore/pipeline.h"
#include "stackcore/sources.h"
#include "stackcore/tiff.h"

#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <vector>

using namespace stackcore;
namespace fs = std::filesystem;

namespace {

int g_pass = 0, g_fail = 0;
void check(bool ok, const char* fmt, ...) {
    char msg[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    printf("  %s  %s\n", ok ? "ok  " : "FAIL", msg);
    fflush(stdout);
    (ok ? g_pass : g_fail)++;
}

struct Rng {   // splitmix64: the same numbers on every PC
    uint64_t s;
    uint64_t next() { uint64_t z = (s += 0x9E3779B97F4A7C15ull); z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
    double uni() { return (double)(next() >> 11) / 9007199254740992.0; }   // [0, 1)
    double sym(double a) { return (2 * uni() - 1) * a; }
};

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
    const uint8_t* b = (const uint8_t*)p;
    for (size_t i = 0; i < n; ++i) { h ^= b[i]; h *= 1099511628211ull; }
    return h;
}

// ---------------------------------------------------------------------------------------------- 1: the frame flags
std::vector<ShiftStep> steps_of(const std::vector<double>& x, const std::vector<double>& y, const std::vector<int>& rows) {
    std::vector<ShiftStep> s(rows.size());
    for (size_t k = 1; k < rows.size(); ++k) s[k] = {x[rows[k]] - x[rows[k - 1]], y[rows[k]] - y[rows[k - 1]], rows[k] - rows[k - 1]};
    return s;
}
std::vector<int> flagged(const ShiftFlags& f, const std::vector<int>& rows) {
    std::vector<int> v;
    for (size_t k = 0; k < rows.size(); ++k) if (f.shifted[k]) v.push_back(rows[k]);
    return v;
}
std::string list(const std::vector<int>& v) {
    std::string s = "[";
    for (size_t i = 0; i < v.size(); ++i) s += (i ? " " : "") + std::to_string(v[i]);
    return s + "]";
}

void test_flags() {
    printf("the shifted flag\n");
    const int n = 120;
    Rng r{7};
    std::vector<double> x(n), y(n);
    for (int k = 0; k < n; ++k) { x[k] = 0.8 * k + r.sym(0.4); y[k] = -1.5 * k + r.sym(0.4); }   // a steady drift with a little scatter
    std::vector<int> all(n);
    for (int k = 0; k < n; ++k) all[k] = k;

    ShiftFlags f = shift_flags(steps_of(x, y, all));
    check(flagged(f, all).empty(), "a steady drift: nothing flagged (%s), limit %.2f px", list(flagged(f, all)).c_str(), f.lim);
    check(std::abs(f.drift_x - 0.8) < 0.1 && std::abs(f.drift_y + 1.5) < 0.1, "the drift is found: (%.2f, %.2f) px a frame", f.drift_x, f.drift_y);

    // the stage is bumped once at frame 40 and stays
    std::vector<double> bx = x, by = y;
    for (int k = 40; k < n; ++k) { bx[k] += 6; by[k] -= 3; }
    f = shift_flags(steps_of(bx, by, all));
    check(flagged(f, all) == std::vector<int>{40}, "a bump that stays: the first frame after it is flagged, alone (%s)", list(flagged(f, all)).c_str());
    const double jx = f.rx[40], jy = f.ry[40];
    std::vector<int> without40;
    for (int k = 0; k < n; ++k) if (k != 40) without40.push_back(k);
    std::vector<ShiftStep> s = steps_of(bx, by, without40);
    f = shift_flags(s);
    check(flagged(f, without40) == std::vector<int>{41}, "... with that frame dropped and its jump not known, the next one is flagged (%s)", list(flagged(f, without40)).c_str());
    s[40].has_jump = true; s[40].jx = jx; s[40].jy = jy;   // (row 40 of the shorter list is frame 41)
    f = shift_flags(s);
    check(flagged(f, without40).empty() && f.cleared[40] == 1, "... with its jump known, nothing is flagged (%s)", list(flagged(f, without40)).c_str());
    std::vector<int> without4041 = without40;
    without4041.erase(without4041.begin() + 40);
    s = steps_of(bx, by, without4041);
    s[40].has_jump = true; s[40].jx = jx; s[40].jy = jy;
    f = shift_flags(s);
    check(flagged(f, without4041).empty(), "... and with the frame after it dropped too, still nothing (%s)", list(flagged(f, without4041)).c_str());

    // one frame jumps and comes back
    bx = x; by = y;
    bx[70] += 6; by[70] -= 3;
    f = shift_flags(steps_of(bx, by, all));
    check(flagged(f, all) == std::vector<int>{70} && f.cleared[71] == 2, "a frame that jumps and comes back is flagged alone (%s)", list(flagged(f, all)).c_str());
    std::vector<int> without70;
    for (int k = 0; k < n; ++k) if (k != 70) without70.push_back(k);
    f = shift_flags(steps_of(bx, by, without70));
    check(flagged(f, without70).empty(), "... and with it dropped nothing is flagged (%s)", list(flagged(f, without70)).c_str());

    // a step of the usual length the wrong way
    bx = x; by = y;
    for (int k = 90; k < n; ++k) { bx[k] -= 1.6; by[k] += 3.0; }   // frame 90 steps back by about one usual step
    f = shift_flags(steps_of(bx, by, all));
    check(flagged(f, all) == std::vector<int>{90}, "a step of the usual length in the opposite direction is flagged (%s)", list(flagged(f, all)).c_str());

    // a second copy of a frame in the list: it did not move, and the stack goes on from it (a quiet stack, so that
    // one drift is well over the limit)
    std::vector<double> qx(n), qy(n);
    for (int k = 0; k < n; ++k) { qx[k] = 0.8 * k + r.sym(0.05); qy[k] = -1.5 * k + r.sym(0.05); }
    std::vector<int> twice;
    for (int k = 0; k < n; ++k) { twice.push_back(k); if (k == 60) twice.push_back(k); }
    f = shift_flags(steps_of(qx, qy, twice));
    check(flagged(f, twice).empty() && f.cleared[61] == 3, "a second copy of a frame is not flagged in a stack that drifts (%s), limit %.2f px", list(flagged(f, twice)).c_str(), f.lim);
    // a frame that stood still and the next one made the way up: it fell behind its neighbours
    bx = qx; by = qy;
    bx[60] = bx[59]; by[60] = by[59];
    f = shift_flags(steps_of(bx, by, all));
    check(flagged(f, all) == std::vector<int>{60} && f.cleared[61] == 2, "a frame that stood still while the stack went on is flagged, alone (%s)", list(flagged(f, all)).c_str());

    // every fifth frame ticked: the limit must not tighten
    std::vector<int> fifth;
    for (int k = 0; k < n; k += 5) fifth.push_back(k);
    f = shift_flags(steps_of(x, y, fifth));
    check(flagged(f, fifth).empty(), "every fifth frame ticked: nothing flagged (%s)", list(flagged(f, fifth)).c_str());

    // very short stacks cannot be flagged
    bool none = true;
    for (int m = 1; m <= 3; ++m) {
        std::vector<int> rows(m);
        for (int k = 0; k < m; ++k) rows[k] = k * 37 % n;
        std::sort(rows.begin(), rows.end());
        f = shift_flags(steps_of(bx, by, rows));
        none = none && flagged(f, rows).empty();
    }
    check(none, "stacks of one to three frames: nothing flagged");

    // all steps equal: the 0.5 px floor
    std::vector<double> ex(n), ey(n);
    for (int k = 0; k < n; ++k) { ex[k] = k; ey[k] = 0; }
    ex[50] += 0.4;
    f = shift_flags(steps_of(ex, ey, all));
    check(flagged(f, all).empty() && f.lim == 0.5, "equal steps and a 0.4 px wobble: under the 0.5 px floor");
    ex[50] += 0.4;
    f = shift_flags(steps_of(ex, ey, all));
    check(flagged(f, all) == std::vector<int>{50}, "... a 0.8 px wobble: flagged (%s)", list(flagged(f, all)).c_str());
}

// ------------------------------------------------------------------------------ 1b: whose files an output folder holds
// a 2 x 2 grey TIFF with a DateTime (none when empty)
void tiny_tiff(const fs::path& p, const std::string& when) {
    std::vector<uint8_t> b;
    auto u16 = [&](unsigned v) { b.push_back((uint8_t)v); b.push_back((uint8_t)(v >> 8)); };
    auto u32 = [&](unsigned v) { u16(v & 0xffff); u16(v >> 16); };
    const unsigned n = when.empty() ? 9 : 10, after = 8 + 2 + n * 12 + 4;
    b = {'I', 'I', 42, 0};
    u32(8);
    u16(n);
    auto tag = [&](unsigned id, unsigned type, unsigned count, unsigned v) { u16(id); u16(type); u32(count); u32(v); };
    tag(256, 4, 1, 2); tag(257, 4, 1, 2); tag(258, 3, 1, 8); tag(259, 3, 1, 1); tag(262, 3, 1, 1);
    tag(273, 4, 1, after); tag(277, 3, 1, 1); tag(278, 4, 1, 2); tag(279, 4, 1, 4);
    if (n == 10) tag(306, 2, 20, after + 4);
    u32(0);
    b.insert(b.end(), 4, 100);
    if (n == 10) { b.insert(b.end(), when.begin(), when.end()); b.push_back(0); }
    std::ofstream(p, std::ios::binary).write((const char*)b.data(), b.size());
}

void test_places() {
    printf("which stack an output folder's files are of\n");
    const fs::path root = fs::temp_directory_path() / ("xltest_places_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path day = root / "a day", out = root / "a day_stacker";
    fs::create_directories(day);
    auto shoot = [&](const fs::path& dir, int from, int to, int hour) {
        std::vector<fs::path> v;
        for (int i = from; i <= to; ++i) {
            char name[32], when[32];
            snprintf(name, sizeof name, "IMG_%04d.tif", i);
            snprintf(when, sizeof when, "2026:12:13 %02d:%02d:%02d", hour, i / 60 % 60, i % 60);
            v.push_back(dir / name);
            tiny_tiff(v.back(), hour < 0 ? "" : when);
        }
        return v;
    };
    auto touch = [](const fs::path& p, int minutes_ago = 0) { std::ofstream(p) << "x"; fs::last_write_time(p, fs::file_time_type::clock::now() - std::chrono::minutes(minutes_ago)); };
    auto place = [&](const std::vector<fs::path>& f) { return output_place(out, f); };
    auto wrote = [&](const OutputPlace& p, const std::vector<fs::path>& f, const std::vector<std::string>& files = {"B.tif"}) {   // as a render leaves it
        fs::create_directories(p.dir);
        for (auto& n : files) touch(p.dir / n);
        std::ofstream(p.dir / "report.json") << "{\n \"per_frame\": [\n  {\"file\": \"x\"}\n ],\n "
                                             << made_from_json(p.dir.filename().string(), add_source(p.before, files, source_frames(f))) << "\n}\n";
    };
    auto render = [&](const std::vector<fs::path>& f, const std::vector<std::string>& files = {"B.tif"}) { const OutputPlace p = place(f); wrote(p, f, files); return p; };
    auto empty = [&] { fs::remove_all(out); };
    auto plus = [](std::vector<fs::path> x, const std::vector<fs::path>& y) { x.insert(x.end(), y.begin(), y.end()); return x; };
    auto every = [](const std::vector<fs::path>& f, int k) { std::vector<fs::path> v; for (size_t i = 0; i < f.size(); i += k) v.push_back(f[i]); return v; };
    const auto a = shoot(day, 100, 159, 10), b = shoot(day, 160, 219, 11);

    OutputPlace p = place(a);
    check(p.dir == out && !p.same && !p.aside, "no files yet: the output folder itself");
    wrote(p, a);
    p = place(a);
    check(p.dir == out && p.same, "the same photos again: the same folder");
    p = place(b);
    check(p.dir == out / "IMG_0160-0219" && !p.same && p.aside, "another stack: a folder of its own (%s)", p.dir.filename().string().c_str());
    wrote(p, b);
    check(place(b).dir == out / "IMG_0160-0219" && place(b).same && place(a).dir == out, "each stack finds its own folder again");
    {
        auto few = every(b, 3);
        few.erase(few.begin());
        p = place(few);
        check(p.dir == out / "IMG_0160-0219" && p.same, "a third of the frames, the first one dropped: the same folder");
        wrote(p, few);
        p = place(b);
        check(p.dir == out / "IMG_0160-0219" && p.same, "all of them after that: the same folder");
    }
    {
        std::vector<fs::path> mix(a.begin() + 40, a.end());   // 20 of a, 60 of b
        mix.insert(mix.end(), b.begin(), b.end());
        check(place(mix).dir == out / "IMG_0160-0219", "mostly the second stack: the second stack's folder");
        std::vector<fs::path> half(a.begin() + 30, a.end());   // 30 of each
        half.insert(half.end(), b.begin(), b.begin() + 30);
        check(!place(half).same, "half of one and half of another: neither one's folder");
    }
    {   // the frames of the whole day rendered by mistake, before or between
        const std::vector<fs::path> all = plus(a, b);
        empty();
        render(all); render(a);
        check(place(a).same && !place(b).same, "both stacks at once, then the first alone: the second one does not replace it");
        empty();
        render(a);
        check(!place(all).same, "the first stack, then both at once: it is not replaced");
        empty();
        render(a);
        const std::vector<fs::path> drift = plus(a, {b.begin(), b.begin() + 40});
        render(drift);
        check(!place(b).same, "a stack, then it with 40 frames of the next, then the next: not the same folder");
        empty();
        render(a, {"B.tif", "C.tif"}); render(every(a, 3)); render(a);
        check(place(a).same && read_made_from(out / "report.json").size() == 1, "a try with a third of the frames between two full renders: one folder, one source");
        touch(out / "Cn.tif");
        check(!place(a).same, "an output nobody wrote down: left alone");
        empty();
        render(a);
        fs::create_directories(out / "v1");
        fs::rename(out / "B.tif", out / "v1" / "B.tif"); fs::copy_file(out / "report.json", out / "v1" / "report.json");
        render(b);
        p = place(a);
        check(p.dir != out / "v1" && p.dir != out && !p.same, "files put aside in another folder stay as they are");
    }
    {   // sweeps: each variant in a folder of its own, sweep.json the list of them
        auto sweep = [&](const std::vector<fs::path>& f) { return output_place(out, f, true); };
        empty();
        wrote(sweep(a), a, {"sweep.json"});
        fs::create_directories(out / "base");
        touch(out / "base" / "B.tif");
        check(sweep(a).same && !sweep(b).same, "a sweep: the same stack's replaced, another's not");
        fs::remove(out / "sweep.json");
        check(sweep(a).same && !sweep(b).same && !place(b).same, "... also after a second one that was cancelled");
        empty();
        render(a);
        p = sweep(b);
        check(!p.same && p.dir != out, "a sweep pointed at another stack's render: a folder of its own");
    }
    empty();
    render(a); render(b);
    {
        for (auto& f : a) fs::last_write_time(f, fs::file_time_type::clock::now() + std::chrono::hours(1));
        check(place(a).same, "the same photos exported again: the same folder");
        shoot(day, 100, 159, 15);
        p = place(a);
        check(!p.same && p.aside && p.dir == out / "IMG_0100-0159", "other photos under the same file names: a folder of their own");
        shoot(day, 100, 159, 10);
    }
    {
        fs::remove(out / "report.json");
        p = place(a);
        check(!p.same && p.aside, "files with nothing that says what they are of: left alone");
        // a folder written by 1.6.0 and before: list.txt only
        std::ofstream l(out / "list.txt");
        for (auto& f : a) l << f.string() << " 1 0 -0.5 0.25\n";
        l.close();
        fs::last_write_time(out / "list.txt", fs::file_time_type::clock::now() + std::chrono::seconds(5));
        check(place(a).same && place(a).dir == out && place(b).same && place(b).dir != out, "a folder of an earlier version, by its list.txt");
        touch(out / "C.tif", 60);
        check(!place(a).same, "... with an output of an earlier render beside it: left alone");
        fs::remove(out / "C.tif");
        shoot(day, 100, 159, 15);
        for (auto& f : a) fs::last_write_time(f, fs::file_time_type::clock::now() + std::chrono::hours(1));
        check(!place(a).same, "... whose frames' files have been written since: left alone");
    }
    {
        const fs::path d2 = root / "no times";
        fs::create_directories(d2);
        const auto n1 = shoot(d2, 1, 20, -1);
        for (auto& f : n1) fs::last_write_time(f, fs::file_time_type::clock::now() - std::chrono::hours(5));
        p = output_place(root / "nt", n1);
        wrote(p, n1);
        check(output_place(root / "nt", n1).same, "photos without a capture time: known by their files' time");
        shoot(d2, 1, 20, -1);
        check(!output_place(root / "nt", n1).same, "... and not once those files are others");
    }
    fs::remove_all(root);
}

// --------------------------------------------------------------------------------------- 2: a whole job on a made stack
struct Img {   // float RGB, interleaved
    int w = 0, h = 0;
    std::vector<float> p;
    Img() {}
    Img(int w_, int h_) : w(w_), h(h_), p((size_t)w_ * h_ * 3) {}
    float* at(int x, int y) { return &p[((size_t)y * w + x) * 3]; }
    const float* at(int x, int y) const { return &p[((size_t)y * w + x) * 3]; }
};

Img blur(const Img& a, double sigma) {
    if (sigma <= 0) return a;
    const int R = (int)std::ceil(3 * sigma);
    std::vector<float> k(2 * R + 1);
    double sum = 0;
    for (int i = -R; i <= R; ++i) sum += k[i + R] = (float)std::exp(-0.5 * i * i / (sigma * sigma));
    for (float& v : k) v = (float)(v / sum);
    Img t(a.w, a.h), o(a.w, a.h);
    for (int y = 0; y < a.h; ++y)
        for (int x = 0; x < a.w; ++x) {
            float acc[3] = {0, 0, 0};
            for (int i = -R; i <= R; ++i) {
                const float* s = a.at(std::clamp(x + i, 0, a.w - 1), y);
                for (int c = 0; c < 3; ++c) acc[c] += k[i + R] * s[c];
            }
            memcpy(t.at(x, y), acc, sizeof acc);
        }
    for (int y = 0; y < a.h; ++y)
        for (int x = 0; x < a.w; ++x) {
            float acc[3] = {0, 0, 0};
            for (int i = -R; i <= R; ++i) {
                const float* s = t.at(x, std::clamp(y + i, 0, a.h - 1));
                for (int c = 0; c < 3; ++c) acc[c] += k[i + R] * s[c];
            }
            memcpy(o.at(x, y), acc, sizeof acc);
        }
    return o;
}

void sample(const Img& a, double x, double y, float out[3]) {   // bilinear, the edge repeated
    x = std::clamp(x, 0.0, a.w - 1.0);
    y = std::clamp(y, 0.0, a.h - 1.0);
    const int x0 = std::min((int)x, a.w - 2), y0 = std::min((int)y, a.h - 2);
    const float fx = (float)(x - x0), fy = (float)(y - y0);
    const float *p00 = a.at(x0, y0), *p10 = a.at(x0 + 1, y0), *p01 = a.at(x0, y0 + 1), *p11 = a.at(x0 + 1, y0 + 1);
    for (int c = 0; c < 3; ++c) out[c] = (1 - fy) * ((1 - fx) * p00[c] + fx * p10[c]) + fy * ((1 - fx) * p01[c] + fx * p11[c]);
}

struct Scene {
    static constexpr int W = 1536, H = 1024, K = 24;
    static constexpr int kJumped = 15, kBlurred = 8;
    static constexpr double sig[5] = {0, 2, 4, 8, 16};
    Img level[5];              // the scene in focus, and blurred
    std::vector<float> depth;  // 0 .. 1 per pixel
    double sx[K], sy[K];       // each frame's shift: frame k shows the scene at p + s[k]

    Scene() {
        Rng r{20261211};
        Img t(W, H);
        // Structure at every size, as a specimen has (a scene of fine grain alone is taken for sensor noise by B):
        // colour patches from 256 px down to 16 px ...
        for (int oct = 0; oct < 5; ++oct) {
            const int cell = 256 >> oct, gw = W / cell + 2, gh = H / cell + 2;
            std::vector<float> g((size_t)gw * gh * 3);
            for (float& v : g) v = (float)r.uni();
            static const float amps[5] = {0.20f, 0.14f, 0.10f, 0.07f, 0.06f};
            for (int y = 0; y < H; ++y)
                for (int x = 0; x < W; ++x) {
                    const int gx = x / cell, gy = y / cell;
                    float fx = (float)(x % cell) / cell, fy = (float)(y % cell) / cell;
                    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy);
                    for (int c = 0; c < 3; ++c) {
                        auto G = [&](int i, int j) { return g[((size_t)(gy + j) * gw + gx + i) * 3 + c]; };
                        t.at(x, y)[c] += amps[oct] * ((1 - fy) * ((1 - fx) * G(0, 0) + fx * G(1, 0)) + fy * ((1 - fx) * G(0, 1) + fx * G(1, 1)));
                    }
                }
        }
        for (float& v : t.p) v += 0.12f;
        // ... bright and dark specks ...
        for (int d = 0; d < 500; ++d) {
            const double cx = r.uni() * W, cy = r.uni() * H, rad = 4 + 10 * r.uni();
            const float v = r.uni() < 0.7 ? 0.30f : -0.2f;
            for (int y = std::max(0, (int)(cy - rad)); y <= std::min(H - 1, (int)(cy + rad)); ++y)
                for (int x = std::max(0, (int)(cx - rad)); x <= std::min(W - 1, (int)(cx + rad)); ++x)
                    if ((x - cx) * (x - cx) + (y - cy) * (y - cy) <= rad * rad) for (int c = 0; c < 3; ++c) t.at(x, y)[c] += v * (c == 2 ? 0.6f : 1.f);
        }
        // ... and thin bright needles
        for (int d = 0; d < 200; ++d) {
            const double cx = r.uni() * W, cy = r.uni() * H, ang = r.uni() * 3.14159265, len = 60 + 190 * r.uni(), wid = 2.5 + 2.5 * r.uni();
            const double ux = std::cos(ang), uy = std::sin(ang);
            const float v = 0.18f + 0.2f * (float)r.uni();
            const int x_lo = std::max(0, (int)(cx - len)), x_hi = std::min(W - 1, (int)(cx + len)), y_lo = std::max(0, (int)(cy - len)), y_hi = std::min(H - 1, (int)(cy + len));
            for (int y = y_lo; y <= y_hi; ++y)
                for (int x = x_lo; x <= x_hi; ++x) {
                    const double along = (x - cx) * ux + (y - cy) * uy, across = -(x - cx) * uy + (y - cy) * ux;
                    if (std::abs(along) <= len / 2 && std::abs(across) <= wid) for (int c = 0; c < 3; ++c) t.at(x, y)[c] += v * (c == 0 ? 1.f : 0.85f);
                }
        }
        for (float& v : t.p) v = std::clamp(v, 0.02f, 0.98f);
        t = blur(t, 1.0);   // (as a lens draws it: the frames' sub-pixel shifts then cost every frame the same)
        for (int i = 0; i < 5; ++i) level[i] = blur(t, sig[i]);
        // the depth: a slope from left to right, and a disc that stands above it with a sharp rim
        depth.resize((size_t)W * H);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                double z = 0.20 + 0.70 * x / W;
                const double dx = x - 0.60 * W, dy = y - 0.45 * H;
                if (dx * dx + dy * dy < 0.18 * H * 0.18 * H) z -= 0.35;
                depth[(size_t)y * W + x] = (float)std::clamp(z, 0.05, 0.95);
            }
        for (int k = 0; k < K; ++k) { sx[k] = 0.31 * k + r.sym(0.3); sy[k] = -0.17 * k + r.sym(0.3); }
        sx[kJumped] += 9; sy[kJumped] += 5;   // one frame jumps sideways and comes back
    }

    // the scene at blur sigma s, at scene position (x, y)
    void at(double x, double y, double s, float out[3]) const {
        s = std::clamp(s, 0.0, 16.0);
        int i = 0;
        while (i < 3 && s > sig[i + 1]) ++i;
        const float f = (float)((s - sig[i]) / (sig[i + 1] - sig[i]));
        float a[3], b[3];
        sample(level[i], x, y, a);
        sample(level[i + 1], x, y, b);
        for (int c = 0; c < 3; ++c) out[c] = (1 - f) * a[c] + f * b[c];
    }
    std::vector<uint8_t> frame(int k) const {
        std::vector<uint8_t> px((size_t)W * H * 3);
        const double focus = (double)k / (K - 1);
        for (int y = 0; y < H; ++y)
            for (int x = 0; x < W; ++x) {
                const double qx = x + sx[k], qy = y + sy[k];
                const int ix = std::clamp((int)std::lround(qx), 0, W - 1), iy = std::clamp((int)std::lround(qy), 0, H - 1);
                double s = 40 * std::abs(depth[(size_t)iy * W + ix] - focus);   // (the blur of a real stack: a frame off by a few is plainly soft)
                if (k == kBlurred) s += 2.5;   // the camera shook during this exposure
                float v[3];
                at(qx, qy, s, v);
                for (int c = 0; c < 3; ++c) px[((size_t)y * W + x) * 3 + c] = (uint8_t)std::clamp((int)std::lround(v[c] * 255.0), 0, 255);
            }
        return px;
    }
};

// an 8-bit RGB TIFF in one strip, no compression
bool write_tiff(const fs::path& p, const std::vector<uint8_t>& px, int w, int h) {
    std::ofstream f(p, std::ios::binary);
    auto u16 = [&](uint16_t v) { f.write((const char*)&v, 2); };
    auto u32 = [&](uint32_t v) { f.write((const char*)&v, 4); };
    auto tag = [&](uint16_t id, uint16_t type, uint32_t n, uint32_t v) { u16(id); u16(type); u32(n); if (type == 3 && n == 1) { u16((uint16_t)v); u16(0); } else u32(v); };
    const uint32_t ifd = 8, ntags = 10, bits_at = ifd + 2 + ntags * 12 + 4, data_at = bits_at + 8;
    f.write("II", 2); u16(42); u32(ifd);
    u16((uint16_t)ntags);
    tag(256, 4, 1, (uint32_t)w);
    tag(257, 4, 1, (uint32_t)h);
    tag(258, 3, 3, bits_at);
    tag(259, 3, 1, 1);
    tag(262, 3, 1, 2);
    tag(273, 4, 1, data_at);
    tag(277, 3, 1, 3);
    tag(278, 4, 1, (uint32_t)h);
    tag(279, 4, 1, (uint32_t)px.size());
    tag(284, 3, 1, 1);
    u32(0);
    u16(8); u16(8); u16(8); u16(0);
    f.write((const char*)px.data(), (std::streamsize)px.size());
    return f.good();
}

// an output read back as float RGB (0 .. 1) with its size, and the hash of its pixel bytes
struct Out { Img img; uint64_t hash = 0; std::string error; };
Out read_out(const fs::path& p) {
    Out o;
    const TiffInfo t = tiff_probe(p);
    if (!t.ok()) { o.error = t.error; return o; }
    if (t.samples != 3 || (t.bits != 8 && t.bits != 16)) { o.error = "not 8 or 16-bit RGB"; return o; }
    const size_t cap = tiff_buffer_capacity(t.pixel_bytes());
    uint8_t* buf = (uint8_t*)_aligned_malloc(cap, kReadAlign);
    const TiffRead r = tiff_read_pixels(p, t, buf, cap);
    if (!r.ok()) { o.error = r.error; _aligned_free(buf); return o; }
    const uint8_t* px = buf + r.data_offset_in_buf;
    o.hash = fnv(px, t.pixel_bytes());
    o.img = Img((int)t.width, (int)t.height);
    const size_t n = (size_t)t.width * t.height * 3;
    if (t.bits == 16) { const uint16_t* s = (const uint16_t*)px; for (size_t i = 0; i < n; ++i) o.img.p[i] = s[i] / 65535.f; }
    else for (size_t i = 0; i < n; ++i) o.img.p[i] = px[i] / 255.f;
    _aligned_free(buf);
    return o;
}

double psnr(const Img& a, const Img& b, int margin) {
    double se = 0;
    size_t n = 0;
    for (int y = margin; y < a.h - margin; ++y)
        for (int x = margin; x < a.w - margin; ++x)
            for (int c = 0; c < 3; ++c) { const double d = a.at(x, y)[c] - b.at(x, y)[c]; se += d * d; ++n; }
    return 10 * std::log10(1.0 / std::max(1e-12, se / n));
}

bool same_T(const std::vector<Similarity>& a, const std::vector<Similarity>& b) {
    return a.size() == b.size() && (a.empty() || !memcmp(a.data(), b.data(), a.size() * sizeof(Similarity)));
}

std::vector<std::string> g_log;

void test_job(const fs::path& ref_file, bool update, bool keep, bool verbose) {
    printf("a whole job on a made stack\n");
    set_log([verbose](const std::string& l) { g_log.push_back(l); if (verbose) printf("      | %s\n", l.c_str()); });
    const fs::path root = fs::temp_directory_path() / ("xltest_" + std::to_string((unsigned)std::chrono::steady_clock::now().time_since_epoch().count()));
    const fs::path frames = root / "frames", out1 = root / "out1", out2 = root / "out2";
    fs::create_directories(frames);
    struct Clean { fs::path p; bool keep; ~Clean() { std::error_code ec; if (!keep) fs::remove_all(p, ec); } } clean{root, keep};
    if (keep) printf("  files kept in %s\n", root.string().c_str());

    auto t0 = std::chrono::steady_clock::now();
    const Scene sc;
    std::vector<fs::path> paths;
    std::vector<uint8_t> ref_frame;
    for (int k = 0; k < Scene::K; ++k) {
        char name[32];
        snprintf(name, sizeof name, "f_%03d.tif", k);
        paths.push_back(frames / name);
        const std::vector<uint8_t> px = sc.frame(k);
        if (!write_tiff(paths.back(), px, Scene::W, Scene::H)) { check(false, "the frame %s could not be written", name); return; }
    }
    printf("  %d frames of %d x %d made in %.1f s\n", Scene::K, Scene::W, Scene::H, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());

    auto job = [&](const fs::path& out) {
        JobOptions jo;
        jo.stack.po.opt.streams_per_gpu = 2;
        jo.align.dir = frames;
        jo.out = out.string();
        jo.stack.outputs = {"B", "C"};
        jo.stack.diagnostics = false;
        return jo;
    };
    auto fail_words = [] { const FailInfo f = take_fail(); return f.detail.empty() ? std::string(g_log.empty() ? "" : g_log.back()) : f.detail; };

    // ---- the render
    JobOptions jo = job(out1);
    AlignOut A;
    int rc = 1;
    try { rc = run_job(jo, A, Hooks{}); } catch (const std::exception& e) { g_log.push_back(e.what()); }
    check(rc == 0, "the render ran (code %d%s%s)", rc, rc ? ": " : "", rc ? fail_words().c_str() : "");
    if (rc != 0) { if (!verbose) for (size_t i = g_log.size() > 15 ? g_log.size() - 15 : 0; i < g_log.size(); ++i) printf("      | %s\n", g_log[i].c_str()); return; }
    check((int)A.T.size() == Scene::K && A.W == Scene::W && A.H == Scene::H, "all %d frames aligned", Scene::K);

    // the shifts: each frame against the reference, either way round (the sign is the engine's convention)
    double e_fwd = 0, e_inv = 0;
    for (int k = 0; k < Scene::K; ++k) {
        const double tx = sc.sx[k] - sc.sx[A.ref], ty = sc.sy[k] - sc.sy[A.ref];
        const double ax = A.T[k].tx - A.T[A.ref].tx, ay = A.T[k].ty - A.T[A.ref].ty;
        e_fwd = std::max(e_fwd, std::hypot(ax - tx, ay - ty));
        e_inv = std::max(e_inv, std::hypot(ax + tx, ay + ty));
    }
    check(std::min(e_fwd, e_inv) < 0.35, "the shifts are found: the worst frame is %.3f px off (limit 0.35)", std::min(e_fwd, e_inv));
    double smin = 1e9, smax = 0;
    for (const Similarity& t : A.T) { const double s = std::hypot(t.zr, t.zi); smin = std::min(smin, s); smax = std::max(smax, s); }
    check(smin > 0.998 && smax < 1.002, "no change of size is invented: scale %.5f .. %.5f", smin, smax);

    // the flags, from the alignment alone
    std::vector<ShiftStep> ss(Scene::K);
    for (int k = 1; k < Scene::K; ++k) ss[k] = {A.T[k].tx - A.T[k - 1].tx, A.T[k].ty - A.T[k - 1].ty, 1};
    const ShiftFlags sf = shift_flags(ss);
    std::vector<int> fl;
    for (int k = 0; k < Scene::K; ++k) if (sf.shifted[k]) fl.push_back(k);
    check(fl == std::vector<int>{Scene::kJumped}, "the frame that jumped is flagged shifted, alone: %s (frame %d jumped)", list(fl).c_str(), Scene::kJumped);
    const FrameSharpness sh = frame_sharpness(A.sharp, 0.9);
    std::vector<int> soft;   // (the two frames at each end are left out: with so little in focus there, they fall off steeply)
    for (size_t k = 2; k + 2 < sh.soft.size(); ++k) if (sh.soft[k]) soft.push_back((int)k);
    check(soft == std::vector<int>{Scene::kBlurred}, "the blurred frame is flagged soft, alone: %s (frame %d is blurred, at %.2f of its neighbours)", list(soft).c_str(),
          Scene::kBlurred, (int)sh.ratio.size() > Scene::kBlurred ? sh.ratio[Scene::kBlurred] : 0.0);

    // the outputs against the scene in focus everywhere, in the reference frame's place
    const int x0 = A.rect[0], y0 = A.rect[1], ow = A.rect[2] - A.rect[0] + 1, oh = A.rect[3] - A.rect[1] + 1;
    Img truth(ow, oh), single(ow, oh);
    const std::vector<uint8_t> rf = sc.frame(A.ref);
    for (int y = 0; y < oh; ++y)
        for (int x = 0; x < ow; ++x) {
            sc.at(x0 + x + sc.sx[A.ref], y0 + y + sc.sy[A.ref], 0, truth.at(x, y));
            for (int c = 0; c < 3; ++c) single.at(x, y)[c] = rf[((size_t)(y0 + y) * Scene::W + x0 + x) * 3 + c] / 255.f;
        }
    const double p_single = psnr(single, truth, 24);
    std::map<std::string, uint64_t> hashes;
    hashes["T"] = fnv(A.T.data(), A.T.size() * sizeof(Similarity));
    for (const char* name : {"B", "C"}) {
        const Out o = read_out(out1 / (std::string(name) + ".tif"));
        if (!o.error.empty()) { check(false, "%s.tif is read back (%s)", name, o.error.c_str()); continue; }
        check(o.img.w == ow && o.img.h == oh, "%s.tif has the size the alignment gave: %d x %d", name, o.img.w, o.img.h);
        if (o.img.w != ow || o.img.h != oh) continue;
        const double p = psnr(o.img, truth, 24);
        check(p > 30 && p > p_single + 6, "%s is close to the scene in focus everywhere: %.1f dB (over 30, and 6 above the middle frame alone at %.1f)", name, p, p_single);
        hashes[name] = o.hash;
    }

    // ---- the same job again: the same bytes
    JobOptions jo2 = job(out2);
    AlignOut A2;
    rc = 1;
    try { rc = run_job(jo2, A2, Hooks{}); } catch (const std::exception& e) { g_log.push_back(e.what()); }
    check(rc == 0, "the second render ran (code %d)", rc);
    if (rc == 0) {
        check(same_T(A.T, A2.T), "two alignments of the same frames are the same, bit for bit");
        for (const char* name : {"B", "C"}) {
            const Out o = read_out(out2 / (std::string(name) + ".tif"));
            check(o.error.empty() && hashes.count(name) && o.hash == hashes[name], "two renders give the same %s.tif, byte for byte", name);
        }
    }

    // ---- Check frames and the kept alignment
    {
        AlignMemo memo;
        JobOptions jc = job(root / "none");
        jc.align.memo = &memo;
        AlignOut C1, C2, C3, C4;
        rc = run_check(jc, C1, Hooks{});
        check(rc == 0 && same_T(C1.T, A.T), "a check gives the render's alignment (code %d)", rc);
        check(!fs::exists(root / "none"), "a check writes nothing");
        JobOptions jc2 = job(root / "none");
        jc2.align.memo = &memo;
        rc = run_check(jc2, C2, Hooks{});
        check(rc == 0 && C2.memo_frames == Scene::K && same_T(C2.T, C1.T), "a second check measures no frame again (%d of %d kept) and gives the same", C2.memo_frames, Scene::K);
        std::vector<fs::path> fewer;
        for (int k = 0; k < Scene::K; ++k) if (k != Scene::kJumped && k != Scene::kBlurred) fewer.push_back(paths[k]);
        JobOptions jc3 = job(root / "none"), jc4 = job(root / "none");
        jc3.align.paths = fewer; jc3.align.memo = &memo;
        jc4.align.paths = fewer;
        const int r3 = run_check(jc3, C3, Hooks{}), r4 = run_check(jc4, C4, Hooks{});
        check(r3 == 0 && r4 == 0 && C3.memo_frames == (int)fewer.size() && same_T(C3.T, C4.T), "after two frames are dropped, the kept alignment equals a fresh one (%d frames kept)", C3.memo_frames);
        if (r3 == 0) {
            std::vector<ShiftStep> s2(fewer.size());
            std::vector<int> row;   // each remaining frame's place in the whole stack
            for (int k = 0; k < Scene::K; ++k) if (k != Scene::kJumped && k != Scene::kBlurred) row.push_back(k);
            for (size_t k = 1; k < fewer.size(); ++k) s2[k] = {C3.T[k].tx - C3.T[k - 1].tx, C3.T[k].ty - C3.T[k - 1].ty, row[k] - row[k - 1]};
            const ShiftFlags f2 = shift_flags(s2);
            int nf = 0;
            for (char c : f2.shifted) nf += c;
            check(nf == 0, "with the jumped frame dropped, no frame is flagged shifted (%d)", nf);
        }
    }

    // ---- the reference hashes
    std::map<std::string, uint64_t> want;
    {
        std::ifstream f(ref_file);
        std::string name, hex;
        while (f >> name >> hex) want[name] = strtoull(hex.c_str(), nullptr, 16);
    }
    if (update) {
        std::ofstream f(ref_file);
        for (auto& [name, h] : hashes) { char hex[32]; snprintf(hex, sizeof hex, "%016llx", (unsigned long long)h); f << name << " " << hex << "\n"; }
        printf("  the reference hashes are written to %s\n", ref_file.string().c_str());
    } else if (ref_file.empty() || want.empty()) {
        printf("  (no reference hashes given: --ref FILE compares the outputs with those of the last accepted render)\n");
    } else {
        for (auto& [name, h] : hashes)
            check(want.count(name) && want[name] == h, "%s is the reference's, byte for byte (%016llx%s)", name == "T" ? "the alignment" : (name + ".tif").c_str(),
                  (unsigned long long)h, want.count(name) && want[name] == h ? "" : ": the render changed; run with --update when that is intended");
    }
    set_log(nullptr);
}

}  // namespace

int main(int argc, char** argv) {
    bool gpu = true, update = false, keep = false, verbose = false;
    fs::path ref;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-gpu") gpu = false;
        else if (a == "--update") update = true;
        else if (a == "--keep") keep = true;
        else if (a == "--verbose") verbose = true;
        else if (a == "--ref" && i + 1 < argc) ref = argv[++i];
        else { fprintf(stderr, "usage: xltest [--no-gpu] [--ref FILE] [--update] [--keep] [--verbose]\n"); return 2; }
    }
    const auto t0 = std::chrono::steady_clock::now();
    test_flags();
    try { test_places(); }
    catch (const std::exception& e) { check(false, "the output folder test ended on an error: %s", e.what()); }
    if (gpu) {
        try { test_job(ref, update, keep, verbose); }
        catch (const std::exception& e) { check(false, "the job test ended on an error: %s", e.what()); }
    }
    printf("\n%d checks passed, %d failed, %.0f s\n", g_pass, g_fail, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    return g_fail ? 1 : 0;
}
