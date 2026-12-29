#include "panorama.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>
#include <thread>

#include <QStringList>

namespace {
struct Plane {
    int w = 0, h = 0;
    std::vector<float> v;
    const float* row(int y) const { return v.data() + (size_t)y * w; }
    float* row(int y) { return v.data() + (size_t)y * w; }
};

// fn(i) for i in 0 .. n-1, on the PC's cores
template <class F> void parallelFor(int n, F fn) {
    const int nt = std::max(1, std::min<int>(n, (int)std::min(16u, std::max(1u, std::thread::hardware_concurrency()))));
    if (nt == 1) { for (int i = 0; i < n; ++i) fn(i); return; }
    std::atomic<int> next{0};
    std::exception_ptr err;   // (out of memory in a worker: carried to the caller)
    std::mutex m;
    auto work = [&] {
        try { for (int i = next++; i < n; i = next++) fn(i); }
        catch (...) { next = n; std::lock_guard<std::mutex> l(m); if (!err) err = std::current_exception(); }
    };
    std::vector<std::thread> th;
    try { for (int t = 1; t < nt; ++t) th.emplace_back(work); } catch (...) {}   // (fewer helpers: this thread works too)
    work();
    for (auto& t : th) t.join();
    if (err) std::rethrow_exception(err);
}

// the tile's luma, every k x k block averaged, 0 .. 1
Plane lumaPlane(const PanoTile& t, int k) {
    Plane p;
    p.w = t.w / k; p.h = t.h / k;
    p.v.resize((size_t)p.w * p.h);
    parallelFor(p.h, [&](int y) {
        float* o = p.row(y);
        for (int x = 0; x < p.w; ++x) {
            double s = 0;
            for (int j = 0; j < k; ++j) {
                const uint16_t* q = t.px.data() + ((size_t)(y * k + j) * t.w + (size_t)x * k) * 3;
                for (int i = 0; i < k; ++i, q += 3) s += 54.0 * q[0] + 183.0 * q[1] + 19.0 * q[2];
            }
            o[x] = (float)(s / (256.0 * 65535.0 * k * k));
        }
    });
    return p;
}

Plane halved(const Plane& p) {
    Plane o;
    o.w = p.w / 2; o.h = p.h / 2;
    o.v.resize((size_t)o.w * o.h);
    for (int y = 0; y < o.h; ++y) {
        const float* a = p.row(2 * y);
        const float* b = p.row(2 * y + 1);
        float* d = o.row(y);
        for (int x = 0; x < o.w; ++x) d[x] = 0.25f * (a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1]);
    }
    return o;
}

// the plane with its local mean (a box of 9 x 9) removed: the picture's structure, whatever its brightness
Plane structure(const Plane& p) {
    Plane m = p;
    std::vector<float> t(p.v.size());
    const int r = 4, w = p.w, h = p.h;
    for (int y = 0; y < h; ++y) {
        const float* s = p.row(y);
        double acc = 0;
        for (int k = -r; k <= r; ++k) acc += s[std::clamp(k, 0, w - 1)];
        for (int x = 0; x < w; ++x) {
            t[(size_t)y * w + x] = (float)(acc / (2 * r + 1));
            acc += s[std::min(w - 1, x + r + 1)] - s[std::max(0, x - r)];
        }
    }
    for (int x = 0; x < w; ++x) {
        double acc = 0;
        for (int k = -r; k <= r; ++k) acc += t[(size_t)std::clamp(k, 0, h - 1) * w + x];
        for (int y = 0; y < h; ++y) {
            m.v[(size_t)y * w + x] = p.v[(size_t)y * w + x] - (float)(acc / (2 * r + 1));
            acc += t[(size_t)std::min(h - 1, y + r + 1) * w + x] - t[(size_t)std::max(0, y - r) * w + x];
        }
    }
    return m;
}

struct Match { double ncc = -2; long n = 0; };

// the correlation of L with R put at (dx, dy) in L's pixels, over the part they share (every step-th pixel)
Match matchAt(const Plane& L, const Plane& R, int dx, int dy, int step) {
    const int x0 = std::max(0, dx), x1 = std::min(L.w, dx + R.w), y0 = std::max(0, dy), y1 = std::min(L.h, dy + R.h);
    if (x1 - x0 < 4 || y1 - y0 < 4) return {};
    double sab = 0, saa = 0, sbb = 0;
    long n = 0;
    for (int y = y0; y < y1; y += step) {
        const float* a = L.row(y) + x0;
        const float* b = R.row(y - dy) + (x0 - dx);
        for (int x = 0; x < x1 - x0; x += step) { sab += (double)a[x] * b[x]; saa += (double)a[x] * a[x]; sbb += (double)b[x] * b[x]; ++n; }
    }
    if (saa <= 0 || sbb <= 0) return {};
    return {sab / std::sqrt(saa * sbb), n};
}

double overlapShare(const Plane& L, const Plane& R, int dx, int dy) {
    const int ow = std::min(L.w, dx + R.w) - std::max(0, dx), oh = std::min(L.h, dy + R.h) - std::max(0, dy);
    if (ow <= 0 || oh <= 0) return 0;
    return (double)ow * oh / std::min((double)L.w * L.h, (double)R.w * R.h);
}

// Whether the match at (dx, dy) is the picture's own and not only its outlines': a straight edge matches as well a
// little further along it, and two shapes with the same outline agree there and nowhere else. The match must drop all
// round the place found, and most of the parts of the overlap that show something must match each by itself.
bool wellPlaced(const Plane& A, const Plane& B, int dx, int dy, double ncc, int step) {
    for (int radius : {8, 9, 10, 11, 13})   // (several: along an edge the match can repeat every few px; photographs fall under 0.3)
        for (int k = 0; k < 64; ++k) {
            const double a = k * 3.14159265358979 / 32;
            if (matchAt(A, B, dx + (int)std::lround(radius * std::cos(a)), dy + (int)std::lround(radius * std::sin(a)), step).ncc > 0.6 * ncc) return false;
        }
    const int x0 = std::max(0, dx), x1 = std::min(A.w, dx + B.w), y0 = std::max(0, dy), y1 = std::min(A.h, dy + B.h);
    const int side = std::max(24, (int)std::sqrt((double)(x1 - x0) * (y1 - y0) / 150.0)), st = std::max(1, side / 48);
    struct Part { double e, ncc; };
    std::vector<Part> parts;
    for (int by = y0; by + side <= y1; by += side)
        for (int bx = x0; bx + side <= x1; bx += side) {
            double ab = 0, aa = 0, bb = 0;
            for (int y = by; y < by + side; y += st)
                for (int x = bx; x < bx + side; x += st) { const double p = A.row(y)[x], q = B.row(y - dy)[x - dx]; ab += p * q; aa += p * p; bb += q * q; }
            parts.push_back({std::max(aa, bb), aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 0.0});
        }
    if (parts.size() < 4) return true;
    std::vector<double> e;
    for (const Part& p : parts) e.push_back(p.e);
    std::nth_element(e.begin(), e.begin() + e.size() * 9 / 10, e.end());
    const double floor = 0.03 * e[e.size() * 9 / 10];
    int some = 0, good = 0;
    for (const Part& p : parts) if (p.e > floor) { ++some; good += p.ncc > 0.3; }
    return 2 * good > some;
}

// Where tile B sits against tile A, from their structure: every shift that leaves a strip of overlap is tried on
// the coarsest level, the best few are followed down to the finest, and the one that matches best there is taken.
// A[0] / B[0] are the finest levels. False when nothing matches well enough (tiles that are not neighbours).
bool registerPair(const std::vector<Plane>& A, const std::vector<Plane>& B, double& dx, double& dy, double& ncc, double& share, const std::atomic<bool>* cancel) {
    const int top = (int)A.size() - 1;
    const Plane& l = A[top];
    const Plane& r = B[top];
    const int mx = std::max(4, (int)(0.08 * std::min(l.w, r.w))), my = std::max(4, (int)(0.08 * std::min(l.h, r.h)));
    const int dx0 = -(r.w - mx), dx1 = l.w - mx, dy0 = -(r.h - my), dy1 = l.h - my;
    const int nx = dx1 - dx0 + 1, ny = dy1 - dy0 + 1;
    if (nx <= 0 || ny <= 0) return false;
    std::vector<float> score((size_t)nx * ny, -1e9f);
    for (int j = 0; j < ny; ++j) {
        if (cancel && cancel->load()) return false;
        for (int i = 0; i < nx; ++i) {
            if (overlapShare(l, r, dx0 + i, dy0 + j) < 0.04) continue;
            const Match m = matchAt(l, r, dx0 + i, dy0 + j, 1);
            if (m.n > 0) score[(size_t)j * nx + i] = (float)(m.ncc * std::sqrt((double)m.n));   // (a small overlap matches well by chance)
        }
    }
    struct Fit { int dx = 0, dy = 0; double ncc = -2; };
    Fit best;
    for (int c = 0; c < 4; ++c) {
        const auto it = std::max_element(score.begin(), score.end());
        if (*it <= 0) break;
        const int i = (int)((it - score.begin()) % nx), j = (int)((it - score.begin()) / nx);
        for (int b = std::max(0, j - 3); b <= std::min(ny - 1, j + 3); ++b)
            for (int a = std::max(0, i - 3); a <= std::min(nx - 1, i + 3); ++a) score[(size_t)b * nx + a] = -1e9f;
        Fit f{dx0 + i, dy0 + j, -2};
        bool lost = false;
        for (int lv = top - 1; lv >= 0 && !lost; --lv) {
            const Plane& a = A[lv];
            const Plane& b = B[lv];
            const double area = overlapShare(a, b, 2 * f.dx, 2 * f.dy) * std::min((double)a.w * a.h, (double)b.w * b.h);
            const int step = std::max(1, (int)std::sqrt(area / 200000.0));
            Fit g;
            for (int v = -2; v <= 2; ++v)
                for (int u = -2; u <= 2; ++u) {
                    const Match m = matchAt(a, b, 2 * f.dx + u, 2 * f.dy + v, step);
                    if (m.n > 0 && m.ncc > g.ncc) g = {2 * f.dx + u, 2 * f.dy + v, m.ncc};
                }
            if (g.ncc < -1) lost = true; else f = g;
        }
        if (top == 0) f.ncc = matchAt(l, r, f.dx, f.dy, 1).ncc;
        if (!lost && f.ncc > best.ncc) best = f;
    }
    share = overlapShare(A[0], B[0], best.dx, best.dy);
    if (best.ncc < 0.25 || share < 0.03) return false;
    // between the pixels of the finest level: the peak of a parabola through the match at -1, 0, +1
    const Plane& a = A[0];
    const Plane& b = B[0];
    const int step = std::max(1, (int)std::sqrt(share * std::min((double)a.w * a.h, (double)b.w * b.h) / 400000.0));
    if (!wellPlaced(a, b, best.dx, best.dy, best.ncc, step)) return false;
    auto peak = [](double p, double q, double s) { const double d = p - 2 * q + s; return d < 0 ? std::clamp(0.5 * (p - s) / d, -0.5, 0.5) : 0.0; };
    const double c = matchAt(a, b, best.dx, best.dy, step).ncc;
    dx = best.dx + peak(matchAt(a, b, best.dx - 1, best.dy, step).ncc, c, matchAt(a, b, best.dx + 1, best.dy, step).ncc);
    dy = best.dy + peak(matchAt(a, b, best.dx, best.dy - 1, step).ncc, c, matchAt(a, b, best.dx, best.dy + 1, step).ncc);
    ncc = best.ncc;
    return true;
}

// which tiles the used links join to tile `from`
std::vector<char> reached(int n, const std::vector<PanoLink>& links, int from, int without = -1) {
    std::vector<char> in(n, 0);
    std::vector<int> todo{from};
    in[from] = 1;
    while (!todo.empty()) {
        const int i = todo.back();
        todo.pop_back();
        for (int k = 0; k < (int)links.size(); ++k) {
            if (!links[k].used || k == without) continue;
            const int j = links[k].a == i ? links[k].b : links[k].b == i ? links[k].a : -1;
            if (j >= 0 && !in[j]) { in[j] = 1; todo.push_back(j); }
        }
    }
    return in;
}
}  // namespace

PanoResult stitchTiles(const std::vector<PanoTile>& tiles, const std::function<void(const QString&)>& progress, const std::atomic<bool>* cancel) {
    PanoResult R;
    const auto t0 = std::chrono::steady_clock::now();
    const int n = (int)tiles.size();
    auto say = [&](const QString& s) { if (progress) progress(s); };
    auto stopped = [&] { if (cancel && cancel->load()) { R.cancelled = true; R.why = "Cancelled."; } return R.cancelled; };
    if (n < 2) { R.why = "A panorama needs two or more tiles."; return R; }
    int maxW = 0, minSide = 1 << 30, maxShort = 0;   // (maxW: the longest side)
    for (const PanoTile& t : tiles) {
        if (t.w < 64 || t.h < 64 || t.px.size() != (size_t)t.w * t.h * 3) { R.why = QString("%1 is too small, or could not be read.").arg(t.name); return R; }
        maxW = std::max({maxW, t.w, t.h});
        maxShort = std::max(maxShort, std::min(t.w, t.h));
        minSide = std::min({minSide, t.w, t.h});
    }
    // the search starts on tiles reduced to about 150 px: one far smaller than the rest would keep it from that
    for (const PanoTile& t : tiles)
        if (std::min(t.w, t.h) < maxShort / 5) { R.why = QString("%1 is %2 x %3 px, far smaller than the other tiles: untick it.").arg(t.name).arg(t.w).arg(t.h); return R; }

    // every tile's structure at the same reductions: the finest about 4000 px wide, halved down to about 150
    const int k0 = std::max(1, (maxW + 4095) / 4096);
    int halvings = 0;
    while ((maxW / k0) >> (halvings + 1) >= 110 && (minSide / k0) >> (halvings + 1) >= 48) ++halvings;
    say(QString("Panorama: reading the structure of %1 tiles…").arg(n));
    std::vector<std::vector<Plane>> lv(n);
    for (int i = 0; i < n; ++i) {
        if (stopped()) return R;
        std::vector<Plane> raw{lumaPlane(tiles[i], k0)};
        for (int h = 0; h < halvings; ++h) raw.push_back(halved(raw.back()));
        lv[i].resize(raw.size());
        parallelFor((int)raw.size(), [&](int q) { lv[i][q] = structure(raw[q]); });
    }

    // every pair of tiles: do they overlap, and where
    say(QString("Panorama: finding where the %1 tiles overlap…").arg(n));
    std::vector<std::pair<int, int>> pairs;
    for (int a = 0; a < n; ++a) for (int b = a + 1; b < n; ++b) pairs.push_back({a, b});
    std::vector<PanoLink> found(pairs.size());
    std::vector<char> has(pairs.size(), 0);
    std::atomic<int> tried{0};
    parallelFor((int)pairs.size(), [&](int q) {
        if (cancel && cancel->load()) return;
        struct Count { std::atomic<int>& n; int all; const std::function<void(const QString&)>& tell;
                       ~Count() { const int k = ++n; if (tell && all >= 40 && k % (all / 20) == 0) tell(QString("Panorama: finding where the tiles overlap, %1 %…").arg(100 * k / all)); } } count{tried, (int)pairs.size(), progress};
        PanoLink L;
        L.a = pairs[q].first; L.b = pairs[q].second;
        double dx = 0, dy = 0;
        if (!registerPair(lv[L.a], lv[L.b], dx, dy, L.match, L.share, cancel)) return;
        L.dx = dx * k0; L.dy = dy * k0;
        L.used = true;
        found[q] = L;
        has[q] = 1;
    });
    if (stopped()) return R;
    std::vector<std::vector<Plane>>().swap(lv);   // (the blending needs the memory)
    for (size_t q = 0; q < pairs.size(); ++q) if (has[q]) R.links.push_back(found[q]);
    if (R.links.empty()) { R.why = "No two of the tiles overlap recognisably. Neighbouring tiles should share a fifth to a third of their width or height."; return R; }

    // two results of one stack (its B and its C) lie on each other: joined, they would be their average
    for (const PanoLink& L : R.links)
        if (L.share > 0.9) { R.why = QString("%1 and %2 show the same view, not neighbouring ones. Tick one image per tile.").arg(tiles[L.a].name, tiles[L.b].name); return R; }

    // the largest group of tiles the links join; the others are left out
    R.placed.assign(n, 0);
    {
        std::vector<char> best;
        int bestN = 0;
        std::vector<char> seen(n, 0);
        for (int i = 0; i < n; ++i) {
            if (seen[i]) continue;
            const std::vector<char> g = reached(n, R.links, i);
            int c = 0;
            for (int j = 0; j < n; ++j) if (g[j]) { seen[j] = 1; ++c; }
            if (c > bestN) { bestN = c; best = g; }
        }
        R.placed = best;
        for (PanoLink& L : R.links) if (!R.placed[L.a] || !R.placed[L.b]) L.used = false;
    }
    // a tile whose best match is a poor one is said, for the eye to check its seam
    for (int i = 0; i < n; ++i) {
        if (!R.placed[i]) continue;
        const PanoLink* best = nullptr;
        for (const PanoLink& L : R.links) if (L.used && (L.a == i || L.b == i) && (!best || L.match > best->match)) best = &L;
        if (best && best->match < 0.6) R.weak << QString("%1 and %2 match poorly (%3 of 1)").arg(tiles[best->a].name, tiles[best->b].name).arg(best->match, 0, 'f', 2);
    }
    R.weak.removeDuplicates();
    int anchor = 0;
    while (!R.placed[anchor]) ++anchor;

    // every tile's place from all its links at once (least squares, by relaxation); a link the others contradict
    // by more than a few px is dropped, as long as its tiles stay joined without it
    std::vector<double> px(n, 0), py(n, 0);
    auto solve = [&] {
        std::fill(px.begin(), px.end(), 0.0);
        std::fill(py.begin(), py.end(), 0.0);
        std::vector<char> set(n, 0);
        set[anchor] = 1;
        for (bool more = true; more;) {   // a first place along the links
            more = false;
            for (const PanoLink& L : R.links) {
                if (!L.used) continue;
                if (set[L.a] && !set[L.b]) { px[L.b] = px[L.a] + L.dx; py[L.b] = py[L.a] + L.dy; set[L.b] = 1; more = true; }
                else if (set[L.b] && !set[L.a]) { px[L.a] = px[L.b] - L.dx; py[L.a] = py[L.b] - L.dy; set[L.a] = 1; more = true; }
            }
        }
        for (int it = 0; it < std::max(400, n * n); ++it)
            for (int i = 0; i < n; ++i) {
                if (!R.placed[i] || i == anchor) continue;
                double sx = 0, sy = 0, sw = 0;
                for (const PanoLink& L : R.links) {
                    if (!L.used) continue;
                    const double w = std::max(0.05, L.match) * std::max(0.02, L.share);
                    if (L.b == i) { sx += w * (px[L.a] + L.dx); sy += w * (py[L.a] + L.dy); sw += w; }
                    else if (L.a == i) { sx += w * (px[L.b] - L.dx); sy += w * (py[L.b] - L.dy); sw += w; }
                }
                if (sw > 0) { px[i] = sx / sw; py[i] = sy / sw; }
            }
    };
    solve();
    for (size_t round = 0; round < R.links.size(); ++round) {
        int worst = -1;
        double worstRes = std::max(3.0, 2.0 * k0);
        for (int k = 0; k < (int)R.links.size(); ++k) {
            const PanoLink& L = R.links[k];
            if (!L.used) continue;
            const double res = std::hypot(px[L.b] - px[L.a] - L.dx, py[L.b] - py[L.a] - L.dy);
            if (res > worstRes) { worstRes = res; worst = k; }
        }
        if (worst < 0) break;
        // (the link that fits worst may be the right one among wrong ones: of the links above the limit, the weakest match goes)
        int drop = -1;
        for (int k = 0; k < (int)R.links.size(); ++k) {
            const PanoLink& L = R.links[k];
            if (!L.used) continue;
            const double res = std::hypot(px[L.b] - px[L.a] - L.dx, py[L.b] - py[L.a] - L.dy);
            if (res <= std::max(3.0, 2.0 * k0)) continue;
            const std::vector<char> g = reached(n, R.links, anchor, k);
            if (!g[L.a] || !g[L.b]) continue;   // the only link to a tile stays
            if (drop < 0 || L.match < R.links[drop].match) drop = k;
        }
        if (drop < 0) break;
        R.links[drop].used = false;
        solve();
    }

    // the canvas: every tile at a whole pixel (a tile is never resampled: its detail stays as it is)
    double minX = 1e18, minY = 1e18, maxX = -1e18, maxY = -1e18;
    for (int i = 0; i < n; ++i) {
        if (!R.placed[i]) continue;
        minX = std::min(minX, px[i]); minY = std::min(minY, py[i]);
        maxX = std::max(maxX, px[i] + tiles[i].w); maxY = std::max(maxY, py[i] + tiles[i].h);
    }
    std::vector<int> ox(n, 0), oy(n, 0);
    R.pos.assign(n, QPointF());
    for (int i = 0; i < n; ++i) {
        ox[i] = (int)std::lround(px[i] - minX); oy[i] = (int)std::lround(py[i] - minY);
        R.pos[i] = QPointF(ox[i], oy[i]);
    }

    // brightness: each tile multiplied so that neighbours agree where they overlap (the mean of the factors is 1).
    // Measured on the tiles' own pixels at the places they get, so that tiles of one brightness stay exactly so.
    R.gain.assign(n, 1.0);
    {
        std::vector<double> lg(n, 0.0);
        struct Ratio { int a, b; double r; };
        std::vector<Ratio> ratios;
        for (const PanoLink& L : R.links) {
            if (!L.used) continue;
            const PanoTile& A = tiles[L.a];
            const PanoTile& B = tiles[L.b];
            const int dx = ox[L.b] - ox[L.a], dy = oy[L.b] - oy[L.a];
            const int x0 = std::max(0, dx), x1 = std::min(A.w, dx + B.w), y0 = std::max(0, dy), y1 = std::min(A.h, dy + B.h);
            if (x1 - x0 < 8 || y1 - y0 < 8) continue;
            const int step = std::max(1, (int)std::sqrt((double)(x1 - x0) * (y1 - y0) / 400000.0));
            double ma = 0, mb = 0;
            for (int y = y0; y < y1; y += step) {
                const uint16_t* p = A.px.data() + ((size_t)y * A.w + x0) * 3;
                const uint16_t* q = B.px.data() + ((size_t)(y - dy) * B.w + (x0 - dx)) * 3;
                for (int x = x0; x < x1; x += step, p += 3 * step, q += 3 * step) {
                    ma += 54.0 * p[0] + 183.0 * p[1] + 19.0 * p[2];
                    mb += 54.0 * q[0] + 183.0 * q[1] + 19.0 * q[2];
                }
            }
            if (ma > 0 && mb > 0) ratios.push_back({L.a, L.b, std::log(mb / ma)});   // gain a * mean a = gain b * mean b
        }
        for (int it = 0; it < std::max(300, n * n); ++it)
            for (int i = 0; i < n; ++i) {
                double s = 0;
                int c = 0;
                for (const Ratio& q : ratios) {
                    if (q.a == i) { s += lg[q.b] + q.r; ++c; }
                    else if (q.b == i) { s += lg[q.a] - q.r; ++c; }
                }
                if (c) lg[i] = s / c;
            }
        double mean = 0;
        int c = 0;
        for (int i = 0; i < n; ++i) if (R.placed[i]) { mean += lg[i]; ++c; }
        mean /= std::max(1, c);
        for (int i = 0; i < n; ++i) if (R.placed[i]) R.gain[i] = std::clamp(std::exp(lg[i] - mean), 0.4, 2.5);
    }

    // Falloff: tiles that are all darker towards their corners (the lens, the lighting) leave dark bands along the
    // seams whatever the blending. Where two tiles overlap, the same spot is seen at two distances from the tile
    // centres, so the overlaps tell the falloff: brightness = exp(p r2 + q r2^2), r2 the squared distance from the
    // centre (1 at the corners), fitted together with the tiles' factors. It is taken only when it explains the
    // overlaps clearly better than the factors alone, and only from four overlaps on that lie in both
    // directions: in a pair or a row the light on the specimen changes along it just as a falloff would.
    double fp = 0, fq = 0;
    {
        bool same = true;
        int used = 0, first = -1;
        for (int i = 0; i < n; ++i) {
            if (!R.placed[i]) continue;
            if (first < 0) first = i;
            same = same && tiles[i].w == tiles[first].w && tiles[i].h == tiles[first].h;
        }
        int across = 0, down = 0;
        for (const PanoLink& L : R.links) if (L.used) { ++used; (std::fabs(L.dx) > std::fabs(L.dy) ? across : down)++; }
        struct Sample { int a, b; double d, u, v, w; int half; };   // d = log(b / a), u = r2b - r2a, v = r2b^2 - r2a^2
        std::vector<Sample> S;
        if (same && used >= 4 && across && down) {
            const int bs = 32;
            int li = -1;
            for (const PanoLink& L : R.links) {
                if (!L.used) continue;
                ++li;
                const PanoTile& A = tiles[L.a];
                const PanoTile& B = tiles[L.b];
                const int dx = ox[L.b] - ox[L.a], dy = oy[L.b] - oy[L.a];
                const int x0 = std::max(0, dx), x1 = std::min(A.w, dx + B.w), y0 = std::max(0, dy), y1 = std::min(A.h, dy + B.h);
                const double hw = 0.5 * A.w, hh = 0.5 * A.h, diag2 = hw * hw + hh * hh;
                for (int by = y0; by + bs <= y1; by += bs)
                    for (int bx = x0; bx + bs <= x1; bx += bs) {
                        double ma = 0, mb = 0;
                        for (int y = by; y < by + bs; y += 2) {
                            const uint16_t* p = A.px.data() + ((size_t)y * A.w + bx) * 3;
                            const uint16_t* q = B.px.data() + ((size_t)(y - dy) * B.w + (bx - dx)) * 3;
                            for (int x = 0; x < bs; x += 2, p += 6, q += 6) {
                                ma += 54.0 * p[0] + 183.0 * p[1] + 19.0 * p[2];
                                mb += 54.0 * q[0] + 183.0 * q[1] + 19.0 * q[2];
                            }
                        }
                        const double full = 256.0 * 65535.0 * (bs / 2) * (bs / 2);
                        ma /= full; mb /= full;
                        if (std::min(ma, mb) < 0.03 || std::max(ma, mb) > 0.95) continue;   // (too dark to compare, or clipped)
                        const double xa = bx + 0.5 * bs - hw, ya = by + 0.5 * bs - hh;
                        const double ra = (xa * xa + ya * ya) / diag2, rb = ((xa - dx) * (xa - dx) + (ya - dy) * (ya - dy)) / diag2;
                        // (the halves: every other overlap)
                        S.push_back({L.a, L.b, std::log(mb / ma), rb - ra, rb * rb - ra * ra, std::clamp(std::min(ma, mb) / 0.2, 0.1, 1.0),
                                     li % 2});
                    }
            }
        }
        // least squares for the tiles' factors (and the falloff, when asked for); the weighted rms of what is left
        auto fit = [&](const std::vector<Sample>& S, bool falloff, std::vector<double>& sol) {
            const int m = n + 2;
            if (S.empty()) { sol.assign(m, 0.0); return 0.0; }
            std::vector<double> rob(S.size(), 1.0);
            double rms = 0;
            sol.assign(m, 0.0);
            for (int round = 0; round < 4; ++round) {
                std::vector<double> M((size_t)m * m, 0.0), rhs(m, 0.0);
                double sw = 0;
                for (size_t k = 0; k < S.size(); ++k) {
                    const Sample& s = S[k];
                    const double w = s.w * rob[k];
                    const int idx[4] = {s.a, s.b, n, n + 1};
                    const double c[4] = {1.0, -1.0, falloff ? s.u : 0.0, falloff ? s.v : 0.0};
                    for (int i = 0; i < 4; ++i) {
                        rhs[idx[i]] += w * c[i] * s.d;
                        for (int j = 0; j < 4; ++j) M[(size_t)idx[i] * m + idx[j]] += w * c[i] * c[j];
                    }
                    sw += w;
                }
                for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) M[(size_t)i * m + j] += 1e-3 * sw / n;   // the factors' mean is 0
                for (int i = 0; i < m; ++i) M[(size_t)i * m + i] += 1e-9 * sw + 1e-12;
                M[(size_t)(n + 1) * m + n + 1] += 2e-3 * sw;   // (the second term only where the overlaps call for it)
                if (!falloff) { M[(size_t)n * m + n] += sw; M[(size_t)(n + 1) * m + n + 1] += sw; }
                for (int c0 = 0; c0 < m; ++c0) {   // Gauss, with the largest pivot
                    int piv = c0;
                    for (int r = c0 + 1; r < m; ++r) if (std::fabs(M[(size_t)r * m + c0]) > std::fabs(M[(size_t)piv * m + c0])) piv = r;
                    if (std::fabs(M[(size_t)piv * m + c0]) < 1e-300) continue;
                    if (piv != c0) { for (int j = 0; j < m; ++j) std::swap(M[(size_t)piv * m + j], M[(size_t)c0 * m + j]); std::swap(rhs[piv], rhs[c0]); }
                    for (int r = 0; r < m; ++r) {
                        if (r == c0) continue;
                        const double f = M[(size_t)r * m + c0] / M[(size_t)c0 * m + c0];
                        if (f == 0) continue;
                        for (int j = c0; j < m; ++j) M[(size_t)r * m + j] -= f * M[(size_t)c0 * m + j];
                        rhs[r] -= f * rhs[c0];
                    }
                }
                for (int i = 0; i < m; ++i) sol[i] = std::fabs(M[(size_t)i * m + i]) > 1e-300 ? rhs[i] / M[(size_t)i * m + i] : 0.0;
                // blocks far off the rest (a reflection that moved, a tile's own dust) count less in the next round
                std::vector<double> res(S.size());
                double s2 = 0, s0 = 0;
                for (size_t k = 0; k < S.size(); ++k) {
                    const Sample& s = S[k];
                    res[k] = s.d - (sol[s.a] - sol[s.b] + sol[n] * s.u + sol[n + 1] * s.v);
                    s2 += s.w * rob[k] * res[k] * res[k]; s0 += s.w * rob[k];
                }
                rms = std::sqrt(s2 / std::max(1e-30, s0));
                std::vector<double> ab(res.size());
                for (size_t k = 0; k < res.size(); ++k) ab[k] = std::fabs(res[k]);
                std::nth_element(ab.begin(), ab.begin() + ab.size() / 2, ab.end());
                const double lim = std::max(0.005, 2.5 * ab[ab.size() / 2]);
                for (size_t k = 0; k < S.size(); ++k) rob[k] = std::fabs(res[k]) <= lim ? 1.0 : lim / std::fabs(res[k]);
            }
            return rms;
        };
        if (S.size() >= 200) {
            std::vector<double> plain, with, h0, h1;
            const double r0 = fit(S, false, plain), r1 = fit(S, true, with);
            const double corner = with[n] + with[n + 1];   // log of the corners against the centre
            // taken when the overlaps agree on it: one half of them and the other give the same falloff, within a
            // third (differences that are not a falloff, such as light that moved with the specimen, do not)
            std::vector<Sample> s0, s1;
            for (const Sample& s : S) (s.half ? s1 : s0).push_back(s);
            fit(s0, true, h0); fit(s1, true, h1);
            const double c0 = h0[n] + h0[n + 1], c1 = h1[n] + h1[n + 1];
            auto close = [](double a, double b) { return a * b > 0 && std::fabs(a - b) < 0.35 * std::max(std::fabs(a), std::fabs(b)); };
            const bool agree = s0.size() >= 100 && s1.size() >= 100 && close(c0, c1) && close(0.5 * h0[n] + 0.25 * h0[n + 1], 0.5 * h1[n] + 0.25 * h1[n + 1]);   // (at the corners and half way)
            R.falloffTried = true;
            R.fitPlain = r0; R.fitFalloff = r1;
            R.cornerFound = std::exp(corner); R.cornerHalf0 = std::exp(c0); R.cornerHalf1 = std::exp(c1);
            if (agree && r1 < 0.9 * r0 && std::fabs(corner) > 0.004 && std::fabs(corner) < 0.5) {
                fp = with[n]; fq = with[n + 1];
                R.corner = std::exp(corner);
                double mean = 0;
                int c = 0;
                for (int i = 0; i < n; ++i) if (R.placed[i]) { mean += with[i]; ++c; }
                mean /= std::max(1, c);
                for (int i = 0; i < n; ++i) if (R.placed[i]) R.gain[i] = std::clamp(std::exp(with[i] - mean), 0.4, 2.5);
            }
        }
    }
    const int kLut = 2048;
    std::vector<float> lut(kLut + 1, 1.0f);   // what a pixel at r2 is multiplied by: the falloff undone
    if (fp != 0 || fq != 0)
        for (int k = 0; k <= kLut; ++k) { const double u = (double)k / kLut; lut[k] = (float)std::clamp(std::exp(-(fp * u + fq * u * u)), 0.6, 1.6); }
    const bool even = fp != 0 || fq != 0;

    const qint64 W = (qint64)std::lround(maxX - minX), H = (qint64)std::lround(maxY - minY);
    if (W * H * 6 > 0xFFF00000ll) {   // (write_tiff_rgb16's limit, with room for the profile)
        R.why = QString("The panorama would be %1 x %2 px. A TIFF file holds 4 GB, about 715 megapixels at 16 bits: join fewer tiles, or tiles rendered at half resolution.").arg(W).arg(H);
        return R;
    }
    if (stopped()) return R;
    say(QString("Panorama: blending %1 x %2 px…").arg(W).arg(H));
    std::vector<float> acc((size_t)W * H * 3, 0.f), wsum((size_t)W * H, 0.f);
    for (int i = 0; i < n; ++i) {
        if (!R.placed[i]) continue;
        if (stopped()) return R;
        const PanoTile& t = tiles[i];
        // a tile counts most at its centre and least at its edges, steeply: where two overlap, the change from one
        // to the other happens in a band about the middle of the overlap
        const float inv = 2.0f / std::min(t.w, t.h), g0 = (float)(R.gain[i] / 65535.0);
        const float hw = 0.5f * t.w, hh = 0.5f * t.h, toLut = kLut / (hw * hw + hh * hh);
        parallelFor(t.h, [&](int y) {
            const int Y = oy[i] + y;
            if (Y < 0 || Y >= H) return;
            const uint16_t* s = t.px.data() + (size_t)y * t.w * 3;
            const int ey = std::min(y + 1, t.h - y);
            const float ry2 = (y + 0.5f - hh) * (y + 0.5f - hh);
            for (int x = 0; x < t.w; ++x, s += 3) {
                const int X = ox[i] + x;
                if (X < 0 || X >= W) continue;
                float w = std::min(std::min(x + 1, t.w - x), ey) * inv;
                w = w * w * w + 1e-9f;
                const float g = even ? g0 * lut[std::min(kLut, (int)(((x + 0.5f - hw) * (x + 0.5f - hw) + ry2) * toLut + 0.5f))] : g0;
                float* a = acc.data() + ((size_t)Y * W + X) * 3;
                a[0] += w * g * s[0]; a[1] += w * g * s[1]; a[2] += w * g * s[2];
                wsum[(size_t)Y * W + X] += w;
            }
        });
    }
    parallelFor((int)H, [&](int y) {
        float* a = acc.data() + (size_t)y * W * 3;
        const float* w = wsum.data() + (size_t)y * W;
        for (int x = 0; x < W; ++x, a += 3) {
            if (w[x] <= 0) continue;
            const float q = 1.0f / w[x];
            a[0] = std::min(1.f, a[0] * q); a[1] = std::min(1.f, a[1] * q); a[2] = std::min(1.f, a[2] * q);
        }
    });

    // the ragged border (tiles never stand exactly in line) is cut off, up to a tenth of a tile on each side; a
    // layout that leaves a hole or a missing corner keeps its whole frame, black where no tile is
    int x0 = 0, y0 = 0, x1 = (int)W, y1 = (int)H;
    {
        const int limit = std::max(8, minSide / 10);
        auto bare = [&](int xa, int ya, int xb, int yb) {   // pixels no tile covers on that line
            long c = 0;
            for (int y = ya; y < yb; ++y) for (int x = xa; x < xb; ++x) c += wsum[(size_t)y * W + x] <= 0;
            return c;
        };
        for (;;) {
            const double l = x0 < limit && x1 - x0 > 2 ? (double)bare(x0, y0, x0 + 1, y1) / (y1 - y0) : 0, r = (int)W - x1 < limit && x1 - x0 > 2 ? (double)bare(x1 - 1, y0, x1, y1) / (y1 - y0) : 0;
            const double t = y0 < limit && y1 - y0 > 2 ? (double)bare(x0, y0, x1, y0 + 1) / (x1 - x0) : 0, b = (int)H - y1 < limit && y1 - y0 > 2 ? (double)bare(x0, y1 - 1, x1, y1) / (x1 - x0) : 0;
            const double m = std::max({l, r, t, b});
            if (m <= 0) break;
            if (m == l) ++x0; else if (m == r) --x1; else if (m == t) ++y0; else --y1;
        }
        if (bare(x0, y0, x1, y1) > 0) { x0 = 0; y0 = 0; x1 = (int)W; y1 = (int)H; }
    }
    if (stopped()) return R;
    R.cropX = x0; R.cropY = y0;
    R.w = x1 - x0; R.h = y1 - y0;
    if (x0 || y0 || R.w != W || R.h != H) {
        for (int y = 0; y < R.h; ++y) std::memmove(acc.data() + (size_t)y * R.w * 3, acc.data() + ((size_t)(y + y0) * W + x0) * 3, (size_t)R.w * 3 * sizeof(float));
        acc.resize((size_t)R.w * R.h * 3);
    }
    R.rgb = std::move(acc);
    R.ok = true;
    R.seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return R;
}

QString PanoResult::summary(const std::vector<PanoTile>& tiles) const {
    QStringList out;
    int in = 0;
    for (char p : placed) in += p != 0;
    out << QString("%1 x %2 px from %3 of %4 tiles in %5 s (cut off at the left %6, at the top %7 px)").arg(w).arg(h).arg(in).arg(tiles.size()).arg(seconds, 0, 'f', 1).arg(cropX).arg(cropY);
    const QString fitted = QString("corners x %1 from all overlaps, x %2 and x %3 from each half; overlaps differ by %4 % with it, %5 % without")
                               .arg(cornerFound, 0, 'f', 3).arg(cornerHalf0, 0, 'f', 3).arg(cornerHalf1, 0, 'f', 3).arg(100 * fitFalloff, 0, 'f', 2).arg(100 * fitPlain, 0, 'f', 2);
    out << (corner != 1.0 ? QString("  falloff evened out: the tiles' corners were %1 % %2 than their centres (%3)").arg(100 * std::fabs(1 - corner), 0, 'f', 1).arg(corner < 1 ? "darker" : "brighter", fitted)
                          : falloffTried ? QString("  no falloff towards the corners taken (%1)").arg(fitted)
                          : QString("  falloff towards the corners not looked for (it takes tiles of one size, in rows and columns)"));
    for (size_t i = 0; i < tiles.size(); ++i)
        out << (i < placed.size() && placed[i] ? QString("  %1 at %2, %3, brightness x %4").arg(tiles[i].name).arg(pos[i].x(), 0, 'f', 0).arg(pos[i].y(), 0, 'f', 0).arg(gain[i], 0, 'f', 3)
                                               : QString("  %1 NOT placed: no overlap with the ones joined was recognised").arg(tiles[i].name));
    for (const QString& w : weak) out << "  check the seam: " + w;
    for (const PanoLink& L : links)
        out << QString("  %1 -> %2: %3, %4 px, match %5, overlap %6 %%7").arg(tiles[L.a].name, tiles[L.b].name).arg(L.dx, 0, 'f', 1).arg(L.dy, 0, 'f', 1).arg(L.match, 0, 'f', 2).arg(100 * L.share, 0, 'f', 0).arg(L.used ? "" : " (left out)");
    return out.join('\n');
}
