#pragma once
// The "shifted" flag of the frame list: which frames jumped sideways against the stack's usual step from frame to
// frame. Plain arithmetic on the alignment's positions (no GPU), so the automated tests run it as it is.
//
// Each step is a vector. The stack's usual step (its drift a frame) is the median of the steps, and a step is judged
// by how far it lies from that drift across its gap, on the scale of one frame's scatter (the root of the gap). The
// limit is 4 x the median of those distances, at least 0.5 px. Two kinds of step over the limit are not flagged:
//   1  the step holds the jump a dropped, flagged frame carried (the stage moved once and stayed: the frame that
//      follows the dropped one did not jump);
//   2  the way back of the frame before, which jumped and is the one flagged;
//   3  no step at all (under half a pixel) in a stack that drifts: a second copy of the frame before it, or two
//      exposures at one position, lies one whole drift off the trend without having jumped. (When the next frame
//      makes the way up, the frame did fall behind its neighbours, and is flagged as any other.)
#include <algorithm>
#include <cmath>
#include <vector>

namespace stackcore {

struct ShiftStep {
    double dx = 0, dy = 0;   // the frame's position minus that of the job's frame before it (full-resolution px)
    int gap = 1;             // how many frames of the list the step spans (1 = neighbours)
    bool has_jump = false;   // flagged frames were left out inside that gap: jx, jy = the sum of the distances
    double jx = 0, jy = 0;   // from the drift they had when they were last measured
};

struct ShiftFlags {
    std::vector<char> shifted;        // per frame: flagged
    std::vector<char> cleared;        // per frame: 0, or why a step over the limit is not flagged (1, 2, 3 above)
    std::vector<double> rx, ry, off;  // per frame: its step minus the drift across its gap, and that vector's length
    std::vector<int> gap;
    double drift_x = 0, drift_y = 0;  // the stack's usual step a frame
    double median_step = 0;           // the median length of a step a frame
    double lim = 0;                   // the limit on off / sqrt(gap)
    double limit(int k) const { return lim * std::sqrt((double)gap[k]); }
    double scatter(int k) const { return off[k] / std::sqrt((double)gap[k]); }   // on the scale the limit is on
};

// steps[0] belongs to the first frame and is not read.
inline ShiftFlags shift_flags(const std::vector<ShiftStep>& s) {
    const int n = (int)s.size();
    ShiftFlags f;
    f.shifted.assign(n, 0);
    f.cleared.assign(n, 0);
    f.rx.assign(n, 0.0);
    f.ry.assign(n, 0.0);
    f.off.assign(n, 0.0);
    f.gap.assign(n, 1);
    if (n < 2) return f;
    auto median = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
    std::vector<double> vx, vy, vl, rho;
    for (int k = 1; k < n; ++k) {
        f.gap[k] = std::max(1, s[k].gap);
        vx.push_back(s[k].dx / f.gap[k]);
        vy.push_back(s[k].dy / f.gap[k]);
        vl.push_back(std::hypot(s[k].dx, s[k].dy) / f.gap[k]);
    }
    f.drift_x = median(vx);
    f.drift_y = median(vy);
    f.median_step = median(vl);
    for (int k = 1; k < n; ++k) {
        f.rx[k] = s[k].dx - f.gap[k] * f.drift_x;
        f.ry[k] = s[k].dy - f.gap[k] * f.drift_y;
        f.off[k] = std::hypot(f.rx[k], f.ry[k]);
        rho.push_back(f.scatter(k));
    }
    f.lim = std::max(4 * median(rho), 0.5);
    const double kStill = 0.5;   // px: a shorter step is a frame that did not move
    for (int k = 1; k < n; ++k) {
        bool over = f.off[k] > f.limit(k);
        if (over && std::hypot(s[k].dx, s[k].dy) <= kStill) {
            const bool caught_up = k + 1 < n && f.off[k + 1] > f.limit(k + 1) &&
                                   std::hypot(f.rx[k] + f.rx[k + 1], f.ry[k] + f.ry[k + 1]) <= f.lim * std::sqrt((double)(f.gap[k] + f.gap[k + 1]));
            if (!caught_up) { over = false; f.cleared[k] = 3; }
        }
        if (over && s[k].has_jump && std::hypot(f.rx[k] - s[k].jx, f.ry[k] - s[k].jy) <= f.limit(k)) { over = false; f.cleared[k] = 1; }
        if (over && f.shifted[k - 1] && std::hypot(f.rx[k] + f.rx[k - 1], f.ry[k] + f.ry[k - 1]) <= f.lim * std::sqrt((double)(f.gap[k] + f.gap[k - 1]))) {
            over = false;
            f.cleared[k] = 2;
        }
        f.shifted[k] = over;
    }
    return f;
}

}  // namespace stackcore
