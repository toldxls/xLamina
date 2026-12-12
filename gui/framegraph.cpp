#include "framegraph.h"

#include <QApplication>
#include <QComboBox>
#include <QContextMenuEvent>
#include <QDateTime>
#include <QDir>
#include <QFile>
#include <QFileDialog>
#include <QFileInfo>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QJsonArray>
#include <QJsonDocument>
#include <QKeyEvent>
#include <QLabel>
#include <QLineEdit>
#include <QMenu>
#include <QMouseEvent>
#include <QPainter>
#include <QPainterPath>
#include <QPushButton>
#include <QRegularExpression>
#include <QSaveFile>
#include <QSplitter>
#include <QTableWidget>
#include <QTextStream>
#include <QVBoxLayout>
#include <QWheelEvent>

#include <algorithm>

#include "prefs.h"

namespace framegraph {

// ----------------------------------------------------------------------------------------------------- the runs

QString Run::title() const { return label.trimmed().isEmpty() ? folder : label.trimmed(); }

double Run::interval() const {
    QVector<double> d;
    for (int k = 1; k < pts.size(); ++k)
        if (std::isfinite(pts[k].time) && std::isfinite(pts[k - 1].time) && pts[k].shot == pts[k - 1].shot + 1) {
            const double s = pts[k].time - pts[k - 1].time;
            if (s > 0 && s < 3600) d << s;
        }
    return d.size() >= 3 ? median(d) : NAN;
}

static QJsonValue num(double v) { return std::isfinite(v) ? QJsonValue(v) : QJsonValue(); }
static double num(const QJsonValue& v) { return v.isDouble() ? v.toDouble() : NAN; }

QJsonObject Run::toJson() const {
    QJsonObject o;
    o["format"] = 1;
    o["label"] = label;
    o["folder"] = folder;
    o["when"] = when;
    o["source"] = source;
    o["shift_limit"] = num(shiftLimit);
    o["sharp_limit"] = num(sharpLimit);
    o["warp_limit"] = num(warpLimit);
    QJsonArray a;
    for (const Point& p : pts) {
        QJsonObject q;
        q["shot"] = p.shot;
        q["name"] = p.name;
        q["shift"] = num(p.shift);
        q["step"] = num(p.step);
        q["sharp"] = num(p.sharp);
        q["warp"] = num(p.warp);
        q["time"] = num(p.time);
        q["flags"] = (int)p.flags;
        q["ticked"] = p.ticked;
        a.append(q);
    }
    o["frames"] = a;
    return o;
}

Run Run::fromJson(const QJsonObject& o) {
    Run r;
    r.label = o["label"].toString();
    r.folder = QFileInfo(o["folder"].toString()).fileName();   // (a name only, whatever the file says)
    r.when = o["when"].toString();
    r.source = o["source"].toString();
    r.shiftLimit = num(o["shift_limit"]);
    r.sharpLimit = num(o["sharp_limit"]);
    r.warpLimit = num(o["warp_limit"]);
    const QJsonArray a = o["frames"].toArray();
    for (int i = 0; i < a.size() && i < 100000; ++i) {
        const QJsonObject q = a[i].toObject();
        Point p;
        p.shot = q["shot"].toInt(i + 1);
        p.name = q["name"].toString().left(260);
        p.shift = num(q["shift"]);
        p.step = num(q["step"]);
        p.sharp = num(q["sharp"]);
        p.warp = num(q["warp"]);
        p.time = num(q["time"]);
        p.flags = (unsigned char)(q["flags"].toInt() & 7);
        p.ticked = q["ticked"].toBool(true);
        r.pts << p;
    }
    return r;
}

QString runsFolder() {
    const QString ini = testEnv("XLAMINA_SETTINGS");
    return !ini.isEmpty() ? QFileInfo(ini).absoluteDir().filePath("frame-checks")
                          : QDir(qEnvironmentVariable("LOCALAPPDATA", QDir::homePath())).filePath("xLamina/frame-checks");
}

static const int kKeepRuns = 300;

bool saveRun(Run& r) {
    if (r.empty()) return false;
    const QString dir = runsFolder();
    if (!QDir().mkpath(dir)) return false;
    if (r.file.isEmpty()) {
        QString base = r.folder;
        base.replace(QRegularExpression("[^A-Za-z0-9_.()-]+"), "_");
        base = base.left(60);
        const QString stamp = QDateTime::fromString(r.when, Qt::ISODate).toString("yyyy-MM-dd_HH-mm-ss");
        QString f = QDir(dir).filePath(QString("%1_%2.json").arg(stamp, base));
        for (int i = 2; QFileInfo::exists(f); ++i) f = QDir(dir).filePath(QString("%1_%2_%3.json").arg(stamp, base).arg(i));
        r.file = f;
    }
    QSaveFile out(r.file);
    if (!out.open(QIODevice::WriteOnly)) return false;
    out.write(QJsonDocument(r.toJson()).toJson(QJsonDocument::Compact));
    if (!out.commit()) return false;
    const QFileInfoList all = QDir(dir).entryInfoList({"*.json"}, QDir::Files, QDir::Time);
    for (int i = kKeepRuns; i < all.size(); ++i) QFile::remove(all[i].absoluteFilePath());
    return true;
}

bool loadRun(const QString& file, Run& r) {
    QFile f(file);
    if (f.size() > 64 * 1024 * 1024 || !f.open(QIODevice::ReadOnly)) return false;
    const QJsonDocument d = QJsonDocument::fromJson(f.readAll());
    if (!d.isObject() || !d.object().contains("frames")) return false;
    r = Run::fromJson(d.object());
    r.file = QFileInfo(file).absoluteFilePath();
    return !r.empty();
}

QList<Run> savedRuns() {
    QList<Run> out;
    const QFileInfoList all = QDir(runsFolder()).entryInfoList({"*.json"}, QDir::Files, QDir::Time);
    for (const QFileInfo& fi : all) {
        Run r;
        if (loadRun(fi.absoluteFilePath(), r)) out << r;
    }
    std::stable_sort(out.begin(), out.end(), [](const Run& a, const Run& b) { return a.when > b.when; });
    return out;
}

// ------------------------------------------------------------------------------------------------- statistics

double median(QVector<double> v) { return percentile(std::move(v), 0.5); }

double percentile(QVector<double> v, double p) {
    if (v.isEmpty()) return NAN;
    std::sort(v.begin(), v.end());
    const double x = p * (v.size() - 1);
    const int i = (int)std::floor(x);
    if (i + 1 >= v.size()) return v.last();
    return v[i] + (x - i) * (v[i + 1] - v[i]);
}

double mannWhitneyP(const QVector<double>& a, const QVector<double>& b) {
    const int n1 = a.size(), n2 = b.size();
    if (n1 < 5 || n2 < 5) return NAN;
    QVector<std::pair<double, int>> all;
    for (double x : a) all.push_back({x, 0});
    for (double x : b) all.push_back({x, 1});
    std::sort(all.begin(), all.end(), [](const auto& x, const auto& y) { return x.first < y.first; });
    const int n = all.size();
    double r1 = 0, ties = 0;
    for (int i = 0; i < n;) {
        int j = i;
        while (j + 1 < n && all[j + 1].first == all[i].first) ++j;
        const double rank = (i + j) / 2.0 + 1, t = j - i + 1;
        ties += t * t * t - t;
        for (int k = i; k <= j; ++k)
            if (all[k].second == 0) r1 += rank;
        i = j + 1;
    }
    const double u = r1 - n1 * (n1 + 1) / 2.0, mu = n1 * (double)n2 / 2;
    const double var = n1 * (double)n2 / 12 * ((n + 1) - ties / ((double)n * (n - 1)));
    if (var <= 0) return 1;
    const double z = (std::abs(u - mu) - 0.5) / std::sqrt(var);
    return std::erfc(std::max(z, 0.0) / std::sqrt(2.0));
}

Summary summarize(const Run& r) {
    Summary s;
    s.frames = r.pts.size();
    s.interval = r.interval();
    for (const Point& p : r.pts) {
        if (std::isfinite(p.shift)) s.shift << p.shift;
        if (std::isfinite(p.sharp)) s.sharpDev << 100 * std::max(0.0, 1 - p.sharp);
        if (std::isfinite(p.warp)) s.warp << p.warp;
        s.nShifted += (p.flags & Shifted) != 0;
        s.nSoft += (p.flags & Soft) != 0;
        s.nWarped += (p.flags & Warped) != 0;
    }
    return s;
}

// ------------------------------------------------------------------------------------------------------ the plot

static bool darkTheme(const QWidget* w) { return w->palette().color(QPalette::Window).lightness() < 128; }

// a round step for about n ticks over the span
static double niceStep(double span, int n) {
    if (!(span > 0)) return 1;
    const double raw = span / std::max(n, 1), mag = std::pow(10.0, std::floor(std::log10(raw)));
    const double f = raw / mag;
    return (f < 1.5 ? 1 : f < 3 ? 2 : f < 7 ? 5 : 10) * mag;
}

static QString fmt(double v, int dec) { return std::isfinite(v) ? QString::number(v, 'f', dec) : QString("–"); }

Plot::Plot(QWidget* parent) : QWidget(parent) {
    setMouseTracking(true);
    setFocusPolicy(Qt::StrongFocus);
    setAttribute(Qt::WA_OpaquePaintEvent);
    panels_[0].title = "Shift";
    panels_[0].unit = "px off the stack's usual step";
    panels_[0].which = 0;
    panels_[1].title = "Sharpness";
    panels_[1].unit = "against the frames around it (1 = as sharp)";
    panels_[1].which = 1;
    panels_[1].below = true;
    panels_[2].title = "Warp";
    panels_[2].unit = "px of shake during the readout";
    panels_[2].which = 2;
}

double Plot::value(const Point& p, int which) const { return which == 0 ? p.shift : which == 1 ? p.sharp : p.warp; }

void Plot::setRun(const Run* run) {
    run_ = run;
    if (hover_ >= 0 && (!run_ || hover_ >= run_->pts.size())) hover_ = -1;
    QSet<int> keep;
    for (int k : sel_)
        if (run_ && k < run_->pts.size()) keep.insert(k);
    sel_ = keep;
    resetZoom();
}

void Plot::setReference(const Run* ref) {
    ref_ = ref;
    resetZoom();
}

void Plot::setSelection(const QSet<int>& s) {
    sel_ = s;
    update();
    emit selectionChanged();
}

void Plot::resetZoom() {
    int lo = 1, hi = 2;
    bool any = false;
    for (const Run* r : {run_, ref_})
        if (r)
            for (const Point& p : r->pts) {
                lo = any ? std::min(lo, p.shot) : p.shot;
                hi = any ? std::max(hi, p.shot) : p.shot;
                any = true;
            }
    if (hi <= lo) hi = lo + 1;
    const double pad = std::max(0.5, (hi - lo) * 0.01);
    fullMin_ = xMin_ = lo - pad;
    fullMax_ = xMax_ = hi + pad;
    update();
}

void Plot::layoutPanels() {
    const double left = 66, right = 18, top = 58, bottom = 40, gapY = 34;
    const double h = std::max(60.0, (height() - top - bottom - 2 * gapY) / 3.0);
    plotBox_ = QRectF(left, top, std::max(50.0, width() - left - right), 3 * h + 2 * gapY);
    for (int i = 0; i < 3; ++i) panels_[i].area = QRectF(left, top + i * (h + gapY), plotBox_.width(), h);
    // the value ranges: the flag's limit stays in view, and a few wild frames do not squash the rest (a value past
    // the top is drawn as a triangle at the edge with its number)
    for (Panel& p : panels_) {
        QVector<double> v;
        for (const Run* r : {run_, ref_})
            if (r)
                for (const Point& q : r->pts)
                    if (const double x = value(q, p.which); std::isfinite(x)) v << x;
        p.limit = !run_ ? NAN : p.which == 0 ? run_->shiftLimit : p.which == 1 ? run_->sharpLimit : run_->warpLimit;
        p.limitColour = p.which == 0 ? col_.shifted : p.which == 1 ? col_.soft : col_.warped;
        if (p.which == 1) {
            double lo = v.isEmpty() ? 0.8 : std::min(*std::min_element(v.begin(), v.end()), 0.98);
            double hi = v.isEmpty() ? 1.1 : std::max(*std::max_element(v.begin(), v.end()), 1.02);
            if (std::isfinite(p.limit)) lo = std::min(lo, p.limit - 0.02);
            lo = std::max(lo, percentile(v, 0.005) - 0.05);   // (a frame at 0.1 would squash the rest)
            const double pad = (hi - lo) * 0.08;
            p.y0 = lo - pad;
            p.y1 = hi + pad;
        } else {
            double hi = v.isEmpty() ? 1 : percentile(v, 0.985) * 1.15;
            if (std::isfinite(p.limit)) hi = std::max(hi, p.limit * 1.3);
            if (!v.isEmpty()) hi = std::max(hi, std::min(*std::max_element(v.begin(), v.end()) * 1.06, hi * 1.6));
            p.y0 = 0;
            p.y1 = std::max(hi, 0.1);
        }
    }
}

double Plot::xOf(double shot) const { return plotBox_.left() + (shot - xMin_) / (xMax_ - xMin_) * plotBox_.width(); }
double Plot::shotAt(double x) const { return xMin_ + (x - plotBox_.left()) / plotBox_.width() * (xMax_ - xMin_); }
double Plot::yOf(const Panel& p, double v) const { return p.area.bottom() - (v - p.y0) / (p.y1 - p.y0) * p.area.height(); }

int Plot::nearest(const QPointF& pos) const {
    if (!run_ || run_->empty() || pos.x() < plotBox_.left() - 8 || pos.x() > plotBox_.right() + 8 ||
        pos.y() < plotBox_.top() - 8 || pos.y() > plotBox_.bottom() + 8)
        return -1;
    const double s = shotAt(pos.x());
    int best = -1;
    double bd = 1e300;
    for (int k = 0; k < run_->pts.size(); ++k) {
        const double d = std::abs(run_->pts[k].shot - s);
        if (d < bd) { bd = d; best = k; }
    }
    // within 14 px of the column, or half a shot when the shots are far apart
    if (best >= 0 && std::abs(xOf(run_->pts[best].shot) - pos.x()) > std::max(14.0, 0.5 * plotBox_.width() / (xMax_ - xMin_))) return -1;
    return best;
}

QColor Plot::pointColour(const Point& p) const {
    // the list's row colour: red shifted, else amber soft, else violet warped
    if (p.flags & Shifted) return col_.shifted;
    if (p.flags & Soft) return col_.soft;
    if (p.flags & Warped) return col_.warped;
    return darkTheme(this) ? QColor(150, 170, 200) : QColor(80, 100, 135);
}

void Plot::paintPanel(QPainter& g, const Panel& p) {
    const bool dark = darkTheme(this);
    const QColor text = palette().color(QPalette::WindowText);
    const QColor muted = dark ? QColor(150, 150, 150) : QColor(110, 110, 110);
    const QColor grid = dark ? QColor(255, 255, 255, 22) : QColor(0, 0, 0, 20);
    const QColor axis = dark ? QColor(255, 255, 255, 70) : QColor(0, 0, 0, 80);
    // title + unit above the panel
    QFont tf = font();
    tf.setBold(true);
    g.setFont(tf);
    g.setPen(text);
    const QFontMetrics tm(tf);
    g.drawText(QPointF(p.area.left(), p.area.top() - 8), p.title);
    g.setFont(font());
    g.setPen(muted);
    g.drawText(QPointF(p.area.left() + tm.horizontalAdvance(p.title) + 8, p.area.top() - 8), p.unit);

    bool any = false;
    if (run_)
        for (const Point& q : run_->pts)
            if (std::isfinite(value(q, p.which))) { any = true; break; }
    if (!any) {
        g.setPen(QPen(axis, 1));
        g.drawRect(p.area);
        g.setPen(muted);
        g.drawText(p.area, Qt::AlignCenter, p.which == 2 ? "Not measured: the rolling-shutter correction is off, or the frames are too few."
                                                         : "Not measured for this stack.");
        return;
    }
    // y grid and labels
    const double st = niceStep(p.y1 - p.y0, std::max(2, (int)(p.area.height() / 38)));
    g.setPen(muted);
    for (double v = std::ceil(p.y0 / st) * st; v <= p.y1 + 1e-9; v += st) {
        const double y = yOf(p, v);
        g.setPen(QPen(grid, 1));
        g.drawLine(QPointF(p.area.left(), y), QPointF(p.area.right(), y));
        g.setPen(muted);
        const int dec = st >= 1 ? 0 : st >= 0.1 ? 1 : 2;
        g.drawText(QRectF(0, y - 9, p.area.left() - 8, 18), Qt::AlignRight | Qt::AlignVCenter, QString::number(v, 'f', dec));
    }
    // x grid (the shot ticks), shared with the axis at the bottom
    const double xs = std::max(1.0, niceStep(xMax_ - xMin_, std::max(2, (int)(p.area.width() / 80))));
    g.setPen(QPen(grid, 1));
    for (double s = std::ceil(xMin_ / xs) * xs; s <= xMax_; s += xs) g.drawLine(QPointF(xOf(s), p.area.top()), QPointF(xOf(s), p.area.bottom()));
    g.setPen(QPen(axis, 1));
    g.drawLine(p.area.bottomLeft(), p.area.bottomRight());

    g.save();
    g.setClipRect(p.area.adjusted(-6, -6, 6, 6));
    // the band past the limit, faintly in the flag's colour, and the limit as a dashed line with its value
    if (std::isfinite(p.limit) && p.limit > p.y0 && p.limit < p.y1) {
        const double y = yOf(p, p.limit);
        QColor band = p.limitColour;
        band.setAlpha(dark ? 14 : 14);
        g.fillRect(p.below ? QRectF(p.area.left(), y, p.area.width(), p.area.bottom() - y) : QRectF(p.area.left(), p.area.top(), p.area.width(), y - p.area.top()), band);
        QPen lp(p.limitColour, 1.2, Qt::DashLine);
        g.setPen(lp);
        g.drawLine(QPointF(p.area.left(), y), QPointF(p.area.right(), y));
        const QString lt = QString("limit %1").arg(p.limit, 0, 'f', 2);
        g.setPen(p.limitColour);
        g.drawText(QRectF(p.area.right() - 150, p.below ? y + 2 : y - 18, 146, 16), Qt::AlignRight | Qt::AlignVCenter, lt);
    } else if (std::isfinite(p.limit)) {   // every frame well inside it: the limit named where it lies, off the scale
        g.setPen(p.limitColour);
        const bool under = p.limit <= p.y0;
        g.drawText(QRectF(p.area.right() - 250, under ? p.area.bottom() - 18 : p.area.top() + 2, 246, 16), Qt::AlignRight | Qt::AlignVCenter,
                   QString("limit %1 (%2 the scale)").arg(p.limit, 0, 'f', 2).arg(under ? "below" : "above"));
    }
    g.setRenderHint(QPainter::Antialiasing, true);
    auto clampY = [&](double v, bool& over, bool& under) {
        over = v > p.y1;
        under = v < p.y0;
        return yOf(p, std::clamp(v, p.y0, p.y1));
    };
    // the compared stack: a grey line and small dots under this one's
    if (ref_) {
        QPainterPath path;
        bool open = false;
        int last = -10;
        QColor rc = dark ? QColor(200, 200, 200, 90) : QColor(60, 60, 60, 80);
        for (const Point& q : ref_->pts) {
            const double v = value(q, p.which);
            if (!std::isfinite(v)) { open = false; continue; }
            bool o, u;
            const QPointF pt(xOf(q.shot), clampY(v, o, u));
            if (open && q.shot == last + 1) path.lineTo(pt); else path.moveTo(pt);
            open = true;
            last = q.shot;
        }
        g.setPen(QPen(rc, 1.2));
        g.setBrush(Qt::NoBrush);
        g.drawPath(path);
        g.setPen(Qt::NoPen);
        g.setBrush(rc);
        for (const Point& q : ref_->pts)
            if (const double v = value(q, p.which); std::isfinite(v)) {
                bool o, u;
                g.drawEllipse(QPointF(xOf(q.shot), clampY(v, o, u)), 2.2, 2.2);
            }
    }
    // this stack: a thin line through the shots in order, then a dot per frame
    if (run_) {
        QPainterPath path;
        bool open = false;
        int last = -10;
        for (const Point& q : run_->pts) {
            const double v = value(q, p.which);
            if (!std::isfinite(v)) { open = false; continue; }
            bool o, u;
            const QPointF pt(xOf(q.shot), clampY(v, o, u));
            if (open && q.shot == last + 1) path.lineTo(pt); else path.moveTo(pt);
            open = true;
            last = q.shot;
        }
        QColor lc = pointColour(Point());
        lc.setAlpha(110);
        g.setPen(QPen(lc, 1.0));
        g.setBrush(Qt::NoBrush);
        g.drawPath(path);
        const double perShot = plotBox_.width() / (xMax_ - xMin_);
        const double r = std::clamp(perShot * 0.32, 2.2, 4.2);
        const QColor surface = palette().color(QPalette::Base);
        // the unflagged first, so a flagged dot is never hidden under one
        for (int pass = 0; pass < 2; ++pass)
            for (int k = 0; k < run_->pts.size(); ++k) {
                const Point& q = run_->pts[k];
                if ((q.flags != 0) != (pass == 1)) continue;
                const double v = value(q, p.which);
                if (!std::isfinite(v)) continue;
                bool o, u;
                const QPointF pt(xOf(q.shot), clampY(v, o, u));
                const QColor c = pointColour(q);
                const double rr = q.flags ? r + 1.0 : r;
                if (o || u) {   // off the scale: a triangle at the edge pointing out, with the value
                    QPolygonF tri;
                    const double s = rr + 1.5, d = o ? -1 : 1;
                    tri << QPointF(pt.x(), pt.y() + d * s) << QPointF(pt.x() - s, pt.y() - d * s * 0.4) << QPointF(pt.x() + s, pt.y() - d * s * 0.4);
                    g.setPen(QPen(surface, 1.5));
                    g.setBrush(q.ticked ? c : Qt::transparent);
                    if (!q.ticked) g.setPen(QPen(c, 1.5));
                    g.drawPolygon(tri);
                    g.setPen(c);
                    g.drawText(QRectF(pt.x() + s + 2, o ? pt.y() : pt.y() - 16, 60, 16), Qt::AlignLeft | Qt::AlignVCenter, fmt(v, 1));
                    continue;
                }
                if (q.ticked) {
                    g.setPen(QPen(surface, 1.2));   // a ring of the background keeps touching dots apart
                    g.setBrush(c);
                } else {   // dropped: hollow
                    g.setPen(QPen(c, 1.5));
                    g.setBrush(surface);
                }
                g.drawEllipse(pt, rr, rr);
            }
        // the selected and the hovered: a ring
        for (int k : sel_) {
            if (k >= run_->pts.size()) continue;
            const double v = value(run_->pts[k], p.which);
            if (!std::isfinite(v)) continue;
            bool o, u;
            g.setPen(QPen(text, 1.6));
            g.setBrush(Qt::NoBrush);
            g.drawEllipse(QPointF(xOf(run_->pts[k].shot), clampY(v, o, u)), r + 4, r + 4);
        }
        if (hover_ >= 0) {
            const double v = value(run_->pts[hover_], p.which);
            if (std::isfinite(v)) {
                bool o, u;
                const QPointF pt(xOf(run_->pts[hover_].shot), clampY(v, o, u));
                g.setPen(QPen(pointColour(run_->pts[hover_]), 2));
                g.setBrush(Qt::NoBrush);
                g.drawEllipse(pt, r + 3, r + 3);
            }
        }
    }
    g.restore();
}

void Plot::paintTip(QPainter& g) {
    if (!run_ || hover_ < 0 || hover_ >= run_->pts.size()) return;
    const Point& p = run_->pts[hover_];
    const bool dark = darkTheme(this);
    const QColor bg = dark ? QColor(38, 38, 42, 245) : QColor(255, 255, 255, 248);
    const QColor border = dark ? QColor(90, 90, 100) : QColor(190, 190, 200);
    const QColor text = palette().color(QPalette::WindowText);
    const QColor muted = dark ? QColor(160, 160, 160) : QColor(105, 105, 105);
    struct Row { QString what, value, note; QColor c; };
    QVector<Row> rows;
    rows.push_back({"Shot", QString::number(p.shot), p.ticked ? QString() : QString("dropped"), QColor()});
    if (hover_ > 0 && std::isfinite(p.time) && std::isfinite(run_->pts[hover_ - 1].time) && run_->pts[hover_ - 1].shot == p.shot - 1)
        rows.push_back({"After the shot before", QString("%1 s").arg(p.time - run_->pts[hover_ - 1].time, 0, 'f', 2), QString(), QColor()});
    if (std::isfinite(p.shift))
        rows.push_back({"Shift", QString("%1 px").arg(p.shift, 0, 'f', 2),
                        QString("moved %1 px; limit %2").arg(fmt(p.step, 2), fmt(run_->shiftLimit, 2)), (p.flags & Shifted) ? col_.shifted : QColor()});
    if (std::isfinite(p.sharp))
        rows.push_back({"Sharpness", fmt(p.sharp, 3), QString("soft under %1").arg(fmt(run_->sharpLimit, 2)), (p.flags & Soft) ? col_.soft : QColor()});
    if (std::isfinite(p.warp))
        rows.push_back({"Warp", QString("%1 px").arg(p.warp, 0, 'f', 2), QString("limit %1").arg(fmt(run_->warpLimit, 2)), (p.flags & Warped) ? col_.warped : QColor()});
    QStringList fl;
    if (p.flags & Shifted) fl << "shifted";
    if (p.flags & Soft) fl << "soft";
    if (p.flags & Warped) fl << "warped";
    const QString hint = p.ticked ? "Double-click or Del: drop it" : "Double-click or Ins: tick it again";

    QFont bf = font();
    bf.setBold(true);
    const QFontMetrics fm(font()), bm(bf);
    const int lh = fm.height() + 3;
    int w1 = 0, w2 = 0, w3 = 0;
    for (const Row& r : rows) {
        w1 = std::max(w1, fm.horizontalAdvance(r.what));
        w2 = std::max(w2, bm.horizontalAdvance(r.value));
        w3 = std::max(w3, fm.horizontalAdvance(r.note));
    }
    const QString head = p.name + (fl.isEmpty() ? QString() : "   " + fl.join(", "));
    const int w = std::max({bm.horizontalAdvance(head), w1 + w2 + w3 + 36, fm.horizontalAdvance(hint)}) + 22;
    const int h = (rows.size() + 2) * lh + 18;
    QPointF at = mouse_ + QPointF(18, 14);
    if (at.x() + w > width() - 4) at.setX(mouse_.x() - w - 18);
    if (at.y() + h > height() - 4) at.setY(std::max(4.0, height() - h - 4.0));
    const QRectF box(at, QSizeF(w, h));
    g.setRenderHint(QPainter::Antialiasing, true);
    g.setPen(QPen(border, 1));
    g.setBrush(bg);
    g.drawRoundedRect(box, 6, 6);
    double y = box.top() + 10 + fm.ascent();
    const double x = box.left() + 11;
    g.setFont(bf);
    g.setPen(text);
    g.drawText(QPointF(x, y), p.name);
    if (!fl.isEmpty()) {
        double fx = x + bm.horizontalAdvance(p.name + "   ");
        for (int i = 0; i < fl.size(); ++i) {
            const QColor c = fl[i] == "shifted" ? col_.shifted : fl[i] == "soft" ? col_.soft : col_.warped;
            g.setPen(c);
            const QString t = fl[i] + (i + 1 < fl.size() ? ", " : "");
            g.drawText(QPointF(fx, y), t);
            fx += bm.horizontalAdvance(t);
        }
    }
    g.setFont(font());
    for (const Row& r : rows) {
        y += lh;
        g.setPen(muted);
        g.drawText(QPointF(x, y), r.what);
        g.setFont(bf);
        g.setPen(r.c.isValid() ? r.c : text);
        g.drawText(QRectF(x + w1 + 12, y - fm.ascent(), w2, lh), Qt::AlignRight | Qt::AlignTop, r.value);
        g.setFont(font());
        g.setPen(muted);
        g.drawText(QPointF(x + w1 + w2 + 24, y), r.note);
    }
    y += lh + 2;
    g.setPen(muted);
    g.drawText(QPointF(x, y), hint);
}

void Plot::paintEvent(QPaintEvent*) {
    QPainter g(this);
    const bool dark = darkTheme(this);
    g.fillRect(rect(), palette().color(QPalette::Base));
    layoutPanels();
    if (!run_ || run_->empty()) {
        g.setPen(dark ? QColor(160, 160, 160) : QColor(100, 100, 100));
        g.drawText(rect(), Qt::AlignCenter, "No frames measured yet: press Check frames (F6) or Render.");
        return;
    }
    // the legend, in one row above the panels
    {
        double x = plotBox_.left();
        const double y = 16;
        g.setRenderHint(QPainter::Antialiasing, true);
        auto item = [&](const QColor& c, const QString& t, int kind) {
            g.setPen(kind == 1 ? QPen(c, 1.5) : QPen(palette().color(QPalette::Base), 1));
            g.setBrush(kind == 1 ? palette().color(QPalette::Base) : c);
            if (kind == 2) {
                g.setPen(QPen(c, 1.4));
                g.drawLine(QPointF(x, y), QPointF(x + 16, y));
                x += 22;
            } else {
                g.drawEllipse(QPointF(x + 4, y), 4, 4);
                x += 13;
            }
            g.setPen(palette().color(QPalette::WindowText));
            g.drawText(QPointF(x, y + fontMetrics().ascent() / 2.0 - 1), t);
            x += fontMetrics().horizontalAdvance(t) + 18;
        };
        item(pointColour(Point()), "not flagged", 0);
        item(col_.shifted, "shifted", 0);
        item(col_.soft, "soft", 0);
        item(col_.warped, "warped", 0);
        item(dark ? QColor(150, 170, 200) : QColor(80, 100, 135), "dropped (unticked)", 1);
        if (ref_) item(dark ? QColor(200, 200, 200, 150) : QColor(60, 60, 60, 140), "compared: " + ref_->title(), 2);
        g.setRenderHint(QPainter::Antialiasing, false);
    }
    for (const Panel& p : panels_) paintPanel(g, p);
    // the shot axis under the last panel
    {
        const QColor muted = dark ? QColor(150, 150, 150) : QColor(110, 110, 110);
        const Panel& p = panels_[2];
        const double xs = std::max(1.0, niceStep(xMax_ - xMin_, std::max(2, (int)(p.area.width() / 80))));
        g.setPen(muted);
        for (double s = std::ceil(xMin_ / xs) * xs; s <= xMax_; s += xs)
            g.drawText(QRectF(xOf(s) - 30, p.area.bottom() + 4, 60, 16), Qt::AlignHCenter | Qt::AlignTop, QString::number((int)std::lround(s)));
        g.drawText(QRectF(p.area.left(), p.area.bottom() + 20, p.area.width(), 16), Qt::AlignHCenter | Qt::AlignTop,
                   "Shot number" + QString(xMin_ > fullMin_ + 1e-6 || xMax_ < fullMax_ - 1e-6 ? "   (zoomed: wheel to zoom, Home for all)" : ""));
    }
    // the hovered shot: a line down all three panels
    if (hover_ >= 0) {
        const QColor cl = dark ? QColor(255, 255, 255, 60) : QColor(0, 0, 0, 55);
        g.setPen(QPen(cl, 1));
        const double x = xOf(run_->pts[hover_].shot);
        for (const Panel& p : panels_) g.drawLine(QPointF(x, p.area.top()), QPointF(x, p.area.bottom()));
    }
    // the rubber band of a drag
    if (dragging_) {
        const double a = std::clamp(pressAt_.x(), plotBox_.left(), plotBox_.right()), b = std::clamp(mouse_.x(), plotBox_.left(), plotBox_.right());
        QColor f = palette().color(QPalette::Highlight);
        f.setAlpha(40);
        g.fillRect(QRectF(std::min(a, b), plotBox_.top(), std::abs(b - a), plotBox_.height()), f);
    }
    paintTip(g);
}

void Plot::mouseMoveEvent(QMouseEvent* e) {
    mouse_ = e->position();
    if (panning_) {
        const double d = (e->position().x() - pressAt_.x()) / plotBox_.width() * (xMax_ - xMin_);
        const double span = xMax_ - xMin_;
        xMin_ = std::clamp(panFrom_ - d, fullMin_, fullMax_ - span);
        xMax_ = xMin_ + span;
        update();
        return;
    }
    if ((e->buttons() & Qt::LeftButton) && !dragging_ && std::abs(e->position().x() - pressAt_.x()) > 5) dragging_ = true;
    const int h = dragging_ ? -1 : nearest(e->position());
    hover_ = h;
    setCursor(h >= 0 ? Qt::PointingHandCursor : Qt::ArrowCursor);
    update();
}

void Plot::mousePressEvent(QMouseEvent* e) {
    pressAt_ = e->position();
    mouse_ = e->position();
    if (e->button() == Qt::MiddleButton || (e->button() == Qt::LeftButton && (e->modifiers() & Qt::AltModifier))) {
        panning_ = true;
        panFrom_ = xMin_;
        setCursor(Qt::ClosedHandCursor);
    }
}

void Plot::mouseReleaseEvent(QMouseEvent* e) {
    if (panning_) {
        panning_ = false;
        setCursor(Qt::ArrowCursor);
        return;
    }
    if (e->button() != Qt::LeftButton || !run_) return;
    const bool add = e->modifiers() & Qt::ControlModifier, range = e->modifiers() & Qt::ShiftModifier;
    if (dragging_) {   // the shots under the band
        dragging_ = false;
        const double a = shotAt(std::min(pressAt_.x(), e->position().x())), b = shotAt(std::max(pressAt_.x(), e->position().x()));
        QSet<int> s = add ? sel_ : QSet<int>();
        for (int k = 0; k < run_->pts.size(); ++k)
            if (run_->pts[k].shot >= a && run_->pts[k].shot <= b) s.insert(k);
        setSelection(s);
        return;
    }
    const int k = nearest(e->position());
    if (k < 0) {
        if (!add) setSelection({});
        return;
    }
    QSet<int> s = add ? sel_ : QSet<int>();
    if (range && anchor_ >= 0) {
        for (int i = std::min(anchor_, k); i <= std::max(anchor_, k); ++i) s.insert(i);
    } else if (add && s.contains(k)) {
        s.remove(k);
    } else {
        s.insert(k);
        anchor_ = k;
    }
    setSelection(s);
    emit pointClicked(k);
}

void Plot::mouseDoubleClickEvent(QMouseEvent* e) {
    const int k = nearest(e->position());
    if (k >= 0) emit toggleTick({k});
}

void Plot::wheelEvent(QWheelEvent* e) {
    if (!run_) return;
    const double steps = e->angleDelta().y() / 120.0;
    if (steps == 0) return;
    if (e->modifiers() & Qt::ShiftModifier) {   // Shift + wheel: along the stack
        const double span = xMax_ - xMin_;
        xMin_ = std::clamp(xMin_ - steps * span * 0.15, fullMin_, fullMax_ - span);
        xMax_ = xMin_ + span;
    } else {   // zoom on the shot under the mouse
        const double at = shotAt(std::clamp(e->position().x(), plotBox_.left(), plotBox_.right()));
        const double f = std::pow(0.8, steps);
        double span = std::clamp((xMax_ - xMin_) * f, 8.0, fullMax_ - fullMin_);
        double lo = at - (at - xMin_) / (xMax_ - xMin_) * span;
        lo = std::clamp(lo, fullMin_, fullMax_ - span);
        xMin_ = lo;
        xMax_ = lo + span;
    }
    hover_ = nearest(e->position());
    update();
    e->accept();
}

void Plot::testHover(int k) {
    if (!run_ || k < 0 || k >= run_->pts.size()) return;
    layoutPanels();
    hover_ = k;
    const Point& p = run_->pts[k];
    const double v = std::isfinite(p.shift) ? p.shift : 0;
    mouse_ = QPointF(xOf(p.shot), yOf(panels_[0], std::clamp(v, panels_[0].y0, panels_[0].y1)));
    update();
}

void Plot::leaveEvent(QEvent*) {
    hover_ = -1;
    update();
}

void Plot::keyPressEvent(QKeyEvent* e) {
    if (!run_ || run_->empty()) return QWidget::keyPressEvent(e);
    QList<int> ks(sel_.begin(), sel_.end());
    std::sort(ks.begin(), ks.end());
    switch (e->key()) {
    case Qt::Key_Delete:
    case Qt::Key_Backspace:
        if (!ks.isEmpty()) emit dropRequested(ks, false);
        return;
    case Qt::Key_Insert:
        if (!ks.isEmpty()) emit dropRequested(ks, true);
        return;
    case Qt::Key_Home:
        resetZoom();
        return;
    case Qt::Key_Escape:
        if (!sel_.isEmpty()) { setSelection({}); return; }
        break;
    case Qt::Key_Left:
    case Qt::Key_Right: {   // step the selection along the stack, the view following it
        int k = ks.isEmpty() ? 0 : e->key() == Qt::Key_Left ? ks.first() - 1 : ks.last() + 1;
        k = std::clamp(k, 0, (int)run_->pts.size() - 1);
        anchor_ = k;
        setSelection({k});
        const double s = run_->pts[k].shot, span = xMax_ - xMin_;
        if (s < xMin_ || s > xMax_) {
            xMin_ = std::clamp(s - span / 2, fullMin_, fullMax_ - span);
            xMax_ = xMin_ + span;
        }
        emit pointClicked(k);
        return;
    }
    default: break;
    }
    QWidget::keyPressEvent(e);
}

void Plot::contextMenuEvent(QContextMenuEvent* e) {
    if (!run_ || run_->empty()) return;
    const int k = nearest(e->pos());
    if (k >= 0 && !sel_.contains(k)) setSelection({k});
    QList<int> ks(sel_.begin(), sel_.end());
    std::sort(ks.begin(), ks.end());
    int ticked = 0;
    for (int i : ks) ticked += run_->pts[i].ticked;
    QMenu m(this);
    const QString n = ks.size() == 1 ? run_->pts[ks[0]].name : QString("%1 frames").arg(ks.size());
    QAction* drop = m.addAction(QString("Drop %1").arg(n) + "\tDel");
    drop->setEnabled(ticked > 0);
    QAction* tick = m.addAction(QString("Tick %1 again").arg(n) + "\tIns");
    tick->setEnabled(ticked < ks.size());
    QAction* show = m.addAction("Show it in the main window");
    show->setEnabled(ks.size() == 1);
    m.addSeparator();
    QAction* all = m.addAction("All shots\tHome");
    all->setEnabled(xMin_ > fullMin_ + 1e-6 || xMax_ < fullMax_ - 1e-6);
    if (ks.isEmpty()) { drop->setEnabled(false); tick->setEnabled(false); }
    QAction* a = m.exec(e->globalPos());
    if (a == drop) emit dropRequested(ks, false);
    else if (a == tick) emit dropRequested(ks, true);
    else if (a == show) emit pointClicked(ks[0]);
    else if (a == all) resetZoom();
}

// ---------------------------------------------------------------------------------------------------- the window

Window::Window(const Colours& c, QWidget* parent) : QWidget(parent, Qt::Window), col_(c) {
    setWindowTitle("Frame graph - xLamina");
    resize(1180, 900);
    QVBoxLayout* v = new QVBoxLayout(this);
    v->setContentsMargins(10, 10, 10, 10);
    v->setSpacing(8);

    QHBoxLayout* top = new QHBoxLayout;
    top->addWidget(new QLabel("Name"));
    label_ = new QLineEdit;
    label_->setPlaceholderText("this stack's name in comparisons, e.g. wait 3 s");
    label_->setToolTip("A name for this stack's measurements (the folder's name when empty). It is kept with them, so the\n"
                       "stack can be picked under Compare with later, e.g. after shooting it again with a longer wait.");
    label_->setMinimumWidth(260);
    label_->setMaximumWidth(340);
    top->addWidget(label_);
    info_ = new QLabel;
    info_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    top->addSpacing(12);
    top->addWidget(info_, 1);
    v->addLayout(top);

    QSplitter* split = new QSplitter(Qt::Vertical);
    plot_ = new Plot;
    plot_->setColours(col_);
    plot_->setToolTip("");
    split->addWidget(plot_);

    QWidget* bottom = new QWidget;
    QVBoxLayout* bl = new QVBoxLayout(bottom);
    bl->setContentsMargins(0, 4, 0, 0);
    QHBoxLayout* cmp = new QHBoxLayout;
    cmp->addWidget(new QLabel("Compare with"));
    compare_ = new QComboBox;
    compare_->setMinimumWidth(380);
    compare_->setToolTip("Another check or render, drawn in grey under this one, and set against it in the table.\n"
                         "Every check and render is kept, so a stack shot again (a longer wait between shots,\n"
                         "another stand) can be set against the first one.");
    cmp->addWidget(compare_);
    QPushButton* openRun = new QPushButton("Open…");
    openRun->setToolTip("Compare with a run kept in another folder (a .json file from the frame-checks folder)");
    cmp->addWidget(openRun);
    cmp->addStretch(1);
    drop_ = new QPushButton("Drop selected");
    drop_->setToolTip("Untick the selected frames in the list (Del). Ctrl+Z in the list ticks them again.");
    tick_ = new QPushButton("Tick again");
    tick_->setToolTip("Tick the selected frames again (Ins)");
    QPushButton* pic = new QPushButton("Save picture…");
    pic->setToolTip("The graph and the table as a PNG");
    QPushButton* csv = new QPushButton("Export CSV…");
    csv->setToolTip("Every frame's numbers, for a spreadsheet");
    for (QPushButton* b : {drop_, tick_, pic, csv}) cmp->addWidget(b);
    bl->addLayout(cmp);
    table_ = new QTableWidget(0, 4);
    table_->setHorizontalHeaderLabels({"Measure", "This stack", "Compared", "Change"});
    table_->verticalHeader()->hide();
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);
    table_->setSelectionMode(QAbstractItemView::NoSelection);
    table_->setFocusPolicy(Qt::NoFocus);
    table_->horizontalHeader()->setSectionResizeMode(0, QHeaderView::Stretch);
    for (int i = 1; i < 4; ++i) table_->horizontalHeader()->setSectionResizeMode(i, QHeaderView::ResizeToContents);
    table_->setAlternatingRowColors(true);
    bl->addWidget(table_, 1);
    verdict_ = new QLabel;
    verdict_->setWordWrap(true);
    verdict_->setTextFormat(Qt::RichText);
    bl->addWidget(verdict_);
    split->addWidget(bottom);
    split->setStretchFactor(0, 3);
    split->setStretchFactor(1, 2);
    split->setSizes({600, 340});
    v->addWidget(split, 1);
    QLabel* help = new QLabel("Click a dot: show the frame · drag: select shots · double-click or Del: drop · Ins: tick again · "
                              "wheel: zoom, Shift + wheel or middle drag: move along · ← →: step");
    help->setStyleSheet("color: gray");
    v->addWidget(help);

    connect(plot_, &Plot::pointClicked, this, [this](int k) { emit showFrame(k); });
    connect(plot_, &Plot::toggleTick, this, [this](QList<int> ks) {
        if (ks.isEmpty() || ks[0] >= live_.pts.size()) return;
        emit setTicks(ks, !live_.pts[ks[0]].ticked);
    });
    connect(plot_, &Plot::dropRequested, this, [this](QList<int> ks, bool tick) { emit setTicks(ks, tick); });
    connect(plot_, &Plot::selectionChanged, this, &Window::updateButtons);
    connect(drop_, &QPushButton::clicked, this, [this] {
        QList<int> ks(plot_->selection().begin(), plot_->selection().end());
        std::sort(ks.begin(), ks.end());
        emit setTicks(ks, false);
    });
    connect(tick_, &QPushButton::clicked, this, [this] {
        QList<int> ks(plot_->selection().begin(), plot_->selection().end());
        std::sort(ks.begin(), ks.end());
        emit setTicks(ks, true);
    });
    connect(pic, &QPushButton::clicked, this, &Window::savePicture);
    connect(csv, &QPushButton::clicked, this, &Window::exportCsv);
    connect(compare_, QOverload<int>::of(&QComboBox::activated), this, &Window::compareWith);
    connect(openRun, &QPushButton::clicked, this, [this] {
        const QString f = QFileDialog::getOpenFileName(this, "Compare with", runsFolder(), "Frame checks (*.json)");
        if (f.isEmpty()) return;
        Run r;
        if (!loadRun(f, r)) { verdict_->setText("That file holds no frame measurements."); return; }
        ref_ = r;
        plot_->setReference(&ref_);
        refreshRuns();
        updateTable();
    });
    connect(label_, &QLineEdit::editingFinished, this, [this] {
        if (live_.empty() || label_->text() == live_.label) return;
        live_.label = label_->text().trimmed();
        saveRun(live_);
        emit liveRenamed(live_.label);
        refreshRuns();
        updateTable();
    });
    plot_->setRun(&live_);
    updateHeader();
    updateButtons();
    refreshRuns();
    updateTable();
}

void Window::setLive(const Run& run) {
    const bool same = !live_.file.isEmpty() && live_.file == run.file;
    live_ = run;
    plot_->setRun(&live_);
    if (!label_->hasFocus()) label_->setText(live_.label);
    if (!same) refreshRuns();
    updateHeader();
    updateButtons();
    updateTable();
}

void Window::clearLive() { setLive(Run()); }

void Window::setTicked(const QVector<char>& ticked) {
    if (ticked.size() != live_.pts.size()) return;
    bool changed = false;
    for (int k = 0; k < ticked.size(); ++k)
        if (live_.pts[k].ticked != (ticked[k] != 0)) { live_.pts[k].ticked = ticked[k] != 0; changed = true; }
    if (!changed) return;
    plot_->update();
    updateHeader();
    updateButtons();
}

void Window::updateHeader() {
    if (live_.empty()) { info_->setText("No frames measured yet."); return; }
    int dropped = 0, sh = 0, so = 0, wa = 0;
    for (const Point& p : live_.pts) {
        dropped += !p.ticked;
        sh += (p.flags & Shifted) != 0;
        so += (p.flags & Soft) != 0;
        wa += (p.flags & Warped) != 0;
    }
    auto span = [](const QColor& c, const QString& t) { return QString("<span style='color:%1; font-weight:600'>%2</span>").arg(c.name(), t); };
    const double iv = live_.interval();
    QString s = QString("<b>%1</b> &nbsp;·&nbsp; %2 frames from the %3 of %4").arg(live_.folder.toHtmlEscaped()).arg(live_.pts.size())
                    .arg(live_.source == "render" ? "render" : "check", QDateTime::fromString(live_.when, Qt::ISODate).toString("d MMM, HH:mm"));
    if (std::isfinite(iv)) s += QString(" &nbsp;·&nbsp; %1 s between shots").arg(iv, 0, 'f', 2);
    s += " &nbsp;·&nbsp; " + span(col_.shifted, QString("%1 shifted").arg(sh)) + ", " + span(col_.soft, QString("%1 soft").arg(so)) + ", " +
         span(col_.warped, QString("%1 warped").arg(wa));
    if (dropped) s += QString(" &nbsp;·&nbsp; %1 dropped").arg(dropped);
    info_->setText(s);
}

void Window::updateButtons() {
    int ticked = 0, n = 0;
    for (int k : plot_->selection())
        if (k < live_.pts.size()) { ++n; ticked += live_.pts[k].ticked; }
    drop_->setEnabled(ticked > 0);
    tick_->setEnabled(ticked < n);
    drop_->setText(n > 1 ? QString("Drop %1 selected").arg(ticked) : "Drop selected");
}

void Window::refreshRuns() {
    saved_ = savedRuns();
    const QString keep = ref_.file;
    compare_->clear();
    compare_->addItem("Nothing");
    int at = 0;
    for (int i = 0; i < saved_.size(); ++i) {
        const Run& r = saved_[i];
        if (!live_.file.isEmpty() && r.file == live_.file) continue;
        const double iv = r.interval();
        QString t = QString("%1   ·   %2 frames, %3").arg(r.title()).arg(r.pts.size())
                        .arg(QDateTime::fromString(r.when, Qt::ISODate).toString("yyyy-MM-dd HH:mm"));
        if (std::isfinite(iv)) t += QString(", %1 s between shots").arg(iv, 0, 'f', 1);
        if (!r.label.trimmed().isEmpty() && r.label.trimmed() != r.folder) t += "   (" + r.folder + ")";
        compare_->addItem(t, i);
        if (!keep.isEmpty() && r.file == keep) at = compare_->count() - 1;
    }
    if (at == 0 && !ref_.empty()) {   // opened from a file outside the folder, or the stack now on show itself
        if (ref_.file == live_.file || !QFileInfo::exists(keep)) {
            ref_ = Run();
            plot_->setReference(nullptr);
        } else {
            compare_->addItem(ref_.title() + "   ·   " + QFileInfo(keep).fileName(), -1);
            at = compare_->count() - 1;
        }
    }
    compare_->setCurrentIndex(at);
}

void Window::compareWith(int index) {
    const QVariant d = compare_->itemData(index);
    if (d.isValid() && d.toInt() < 0) return;   // the file opened with Open, still compared
    if (!d.isValid()) {
        ref_ = Run();
        plot_->setReference(nullptr);
    } else {
        ref_ = saved_.value(d.toInt());
        plot_->setReference(ref_.empty() ? nullptr : &ref_);
    }
    updateTable();
}

void Window::updateTable() {
    const bool haveRef = !ref_.empty();
    table_->setColumnHidden(2, !haveRef);
    table_->setColumnHidden(3, !haveRef);
    table_->setHorizontalHeaderItem(2, new QTableWidgetItem(haveRef ? ref_.title() : QString("Compared")));
    table_->setHorizontalHeaderItem(1, new QTableWidgetItem(live_.empty() ? QString("This stack") : live_.title()));
    table_->setRowCount(0);
    if (live_.empty()) { verdict_->clear(); return; }
    const Summary a = summarize(live_), b = haveRef ? summarize(ref_) : Summary();
    const QColor better(70, 170, 90), worse(215, 85, 75), muted(140, 140, 140);
    struct Verdict { QString what; double change; double p; };
    QVector<Verdict> verdicts;
    auto row = [&](const QString& what, const QString& tip, const QString& va, const QString& vb, const QString& change, const QColor& c) {
        const int r = table_->rowCount();
        table_->insertRow(r);
        auto cell = [&](int col, const QString& t, bool right) {
            QTableWidgetItem* it = new QTableWidgetItem(t);
            it->setToolTip(tip);
            if (right) it->setTextAlignment(Qt::AlignRight | Qt::AlignVCenter);
            table_->setItem(r, col, it);
            return it;
        };
        cell(0, what, false);
        cell(1, va, true);
        cell(2, vb, true);
        QTableWidgetItem* ch = cell(3, change, false);
        if (c.isValid()) ch->setForeground(c);
    };
    // a measure where smaller is better: the change in %, and whether it is more than chance (Mann-Whitney on the
    // frames' values: the two stacks' frames as two samples)
    auto measure = [&](const QString& what, const QString& tip, const QVector<double>& va, const QVector<double>& vb, double p, int dec,
                       const QString& unit, bool verdictRow) {
        auto mean = [](const QVector<double>& v) { double s = 0; for (double x : v) s += x; return v.isEmpty() ? NAN : s / v.size(); };
        const double ma = p < 0 ? mean(va) : percentile(va, p), mb = p < 0 ? mean(vb) : percentile(vb, p);
        QString change;
        QColor c;
        if (haveRef && std::isfinite(ma) && std::isfinite(mb) && mb > 0) {
            const double pct = 100 * (ma / mb - 1);
            const double pv = p == 0.5 || p < 0 ? mannWhitneyP(va, vb) : NAN;
            const bool clear = std::isfinite(pv) ? pv < 0.05 : std::abs(pct) >= 25;
            change = QString("%1%2 %").arg(pct > 0 ? "+" : "").arg(pct, 0, 'f', 0);
            if (std::isfinite(pv)) change += clear ? QString(pct < 0 ? "  lower" : "  higher") + (pv < 0.001 ? QString(" (p < 0.001)") : QString(" (p = %1)").arg(pv, 0, 'f', 3))
                                                   : QString("  could be chance (p = %1)").arg(pv, 0, 'f', 2);
            c = !std::isfinite(pv) || !clear ? muted : pct < 0 ? better : worse;   // (a tail is shown, not tested)
            if (verdictRow) verdicts.push_back({what, pct, std::isfinite(pv) ? pv : NAN});
        }
        row(what, tip, va.isEmpty() ? QString("–") : QString("%1 %2").arg(ma, 0, 'f', dec).arg(unit),
            vb.isEmpty() || !haveRef ? QString("–") : QString("%1 %2").arg(mb, 0, 'f', dec).arg(unit), change, c);
    };
    auto count = [&](const QString& what, int na, int fa, int nb, int fb) {
        const double pa = fa ? 100.0 * na / fa : NAN, pb = fb ? 100.0 * nb / fb : NAN;
        QString change;
        QColor c;
        if (haveRef && std::isfinite(pa) && std::isfinite(pb)) {
            const double d = pa - pb;
            // two shares: a z test on the pooled share
            const double pp = (na + nb) / double(fa + fb), se = std::sqrt(pp * (1 - pp) * (1.0 / fa + 1.0 / fb));
            const double pv = se > 0 ? std::erfc(std::abs(d / 100) / se / std::sqrt(2.0)) : 1;
            change = QString("%1%2 points").arg(d > 0 ? "+" : "").arg(d, 0, 'f', 1);
            const bool clear = pv < 0.05;
            if (na * fb == nb * fa) change = "same share";
            else if (!clear) change += "  could be chance";
            c = !clear || d == 0 ? muted : d < 0 ? better : worse;
        }
        row(what, "The share of the frames flagged", QString("%1 (%2 %)").arg(na).arg(pa, 0, 'f', 1),
            haveRef ? QString("%1 (%2 %)").arg(nb).arg(pb, 0, 'f', 1) : QString(), change, c);
    };
    {
        QString iv = std::isfinite(a.interval) ? QString("%1 s").arg(a.interval, 0, 'f', 2) : QString("–");
        QString ivb = haveRef && std::isfinite(b.interval) ? QString("%1 s").arg(b.interval, 0, 'f', 2) : QString("–");
        row("Frames", "", QString::number(a.frames), haveRef ? QString::number(b.frames) : QString(), QString(), QColor());
        row("Time between shots (median)", "From the capture times in the files (EXIF). The wait set on the stand shows here.", iv, ivb, QString(), QColor());
    }
    const QString shiftTip = "How far each frame's step lay from the stack's steady step a frame: the stage or stand moving.";
    measure("Shift off the usual step, median", shiftTip, a.shift, b.shift, 0.5, 2, "px", true);
    measure("Shift off the usual step, worst 5 % from", shiftTip, a.shift, b.shift, 0.95, 2, "px", false);
    count("Shifted frames", a.nShifted, a.frames, b.nShifted, b.frames);
    const QString sharpTip = "How much sharpness each frame lost against the frames around it (0 % when it is as sharp or sharper):\n"
                             "blur from movement during the exposure. Blur that every frame shares does not show in it.";
    measure("Sharpness lost to its neighbours, mean", sharpTip, a.sharpDev, b.sharpDev, -1, 2, "%", true);
    measure("Sharpness lost to its neighbours, worst 5 % from", sharpTip, a.sharpDev, b.sharpDev, 0.95, 2, "%", false);
    count("Soft frames", a.nSoft, a.frames, b.nSoft, b.frames);
    const QString warpTip = "How far the picture was bent by shake while the sensor was read out.";
    measure("Warp, median", warpTip, a.warp, b.warp, 0.5, 2, "px", true);
    measure("Warp, worst 5 % from", warpTip, a.warp, b.warp, 0.95, 2, "px", false);
    count("Warped frames", a.nWarped, a.frames, b.nWarped, b.frames);
    table_->resizeRowsToContents();

    if (!haveRef) {
        verdict_->setText("<span style='color:gray'>Pick a stack under Compare with to set this one against it: the same specimen and "
                          "magnification shot with another wait between shots shows whether the wait changed the vibration.</span>");
        return;
    }
    QStringList parts;
    for (const Verdict& v : verdicts) {
        const bool clear = std::isfinite(v.p) && v.p < 0.05;
        const QString name = v.what.section(',', 0, 0).toLower();
        const QColor c = !clear ? muted : v.change < 0 ? better : worse;
        parts << (!clear ? QString("<span style='color:%1'>%2 no clear change (%3%4 %, could be chance)</span>")
                               .arg(c.name(), name, v.change > 0 ? "+" : "").arg(v.change, 0, 'f', 0)
                         : QString("<span style='color:%1'>%2 %3 by %4 %</span>")
                               .arg(c.name(), name, v.change < 0 ? "lower" : "higher").arg(std::abs(v.change), 0, 'f', 0));
    }
    QString note;
    if (std::isfinite(a.interval) && std::isfinite(b.interval))
        note = QString(" (%1 s against %2 s between shots)").arg(a.interval, 0, 'f', 1).arg(b.interval, 0, 'f', 1);
    verdict_->setText(QString("<b>This stack against %1%2:</b> %3.<br><span style='color:gray'>Lower is steadier. \"Could be chance\": the "
                              "difference is within what two stacks shot the same way would show (p over 0.05). Shift and warp are in "
                              "pixels, so compare stacks at the same magnification and frame size.</span>")
                          .arg(ref_.title().toHtmlEscaped(), note, parts.join("; ")));
}

void Window::testCompare(int i) {
    if (i < 0 || i >= compare_->count()) return;
    compare_->setCurrentIndex(i);
    compareWith(i);
}

QString Window::testTable() const {
    QStringList rows;
    for (int r = 0; r < table_->rowCount(); ++r) {
        QStringList c;
        for (int k = 0; k < 4; ++k) c << (table_->item(r, k) ? table_->item(r, k)->text() : QString());
        rows << c.join(" | ");
    }
    return rows.join("\n") + "\n" + verdict_->text();
}

void Window::savePicture() {
    const QString f = QFileDialog::getSaveFileName(this, "Save picture", QDir::home().filePath(live_.folder + "_frame_graph.png"), "PNG (*.png)");
    if (f.isEmpty()) return;
    if (!grab().save(f, "PNG")) verdict_->setText("The picture could not be written there.");
}

void Window::exportCsv() {
    if (live_.empty()) return;
    const QString f = QFileDialog::getSaveFileName(this, "Export CSV", QDir::home().filePath(live_.folder + "_frames.csv"), "CSV (*.csv)");
    if (f.isEmpty()) return;
    QSaveFile out(f);
    if (!out.open(QIODevice::WriteOnly | QIODevice::Text)) return;
    QTextStream s(&out);
    auto v = [](double x, int d) { return std::isfinite(x) ? QString::number(x, 'f', d) : QString(); };
    s << "shot,file,ticked,shift_px,shift_limit_px,moved_px,sharpness,soft_under,warp_px,warp_limit_px,shifted,soft,warped,seconds_after_previous\n";
    for (int k = 0; k < live_.pts.size(); ++k) {
        const Point& p = live_.pts[k];
        const double dt = k > 0 && std::isfinite(p.time) && std::isfinite(live_.pts[k - 1].time) ? p.time - live_.pts[k - 1].time : NAN;
        QString name = p.name;
        name.replace('"', "\"\"");
        s << p.shot << ",\"" << name << "\"," << (p.ticked ? 1 : 0) << "," << v(p.shift, 3) << "," << v(live_.shiftLimit, 3) << ","
          << v(p.step, 3) << "," << v(p.sharp, 4) << "," << v(live_.sharpLimit, 3) << "," << v(p.warp, 3) << "," << v(live_.warpLimit, 3) << ","
          << ((p.flags & Shifted) ? 1 : 0) << "," << ((p.flags & Soft) ? 1 : 0) << "," << ((p.flags & Warped) ? 1 : 0) << "," << v(dt, 3) << "\n";
    }
    s.flush();
    out.commit();
}

}  // namespace framegraph
