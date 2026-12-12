#pragma once
// The frame graph (Render > Frame graph, the Graph button beside Check frames): each frame's shift, sharpness and
// warp against its shot number, coloured as the frame list colours its rows, with the frames to drop picked on the
// graph itself. Every check and render keeps its numbers in a small file (%LOCALAPPDATA%\xLamina\frame-checks), so
// one stack can be set against another (a longer wait between shots, another stand) with a measure of the change.

#include <QColor>
#include <QJsonObject>
#include <QList>
#include <QSet>
#include <QString>
#include <QVector>
#include <QWidget>

#include <cmath>

class QComboBox;
class QLabel;
class QLineEdit;
class QPushButton;
class QTableWidget;

namespace framegraph {

enum Flag : unsigned char { Shifted = 1, Soft = 2, Warped = 4 };

// the list's colours (mainwindow.cpp passes its own, so the two cannot drift apart)
struct Colours {
    QColor shifted, soft, warped;
};

struct Point {
    int shot = 0;         // the frame's place in the list, from 1 (the shooting order when the list is sorted)
    QString name;
    double shift = NAN;   // px the step to this frame lay off the stack's usual step, on one frame's scale (NaN: first frame)
    double step = NAN;    // px the frame moved from the frame before it
    double sharp = NAN;   // focus energy against the frames around it, 1 = as they are (NaN: not measured)
    double warp = NAN;    // px of shake during the sensor's readout (NaN: not measured)
    double time = NAN;    // capture time, seconds (EXIF with its sub-seconds); NaN when the file has none
    unsigned char flags = 0;
    bool ticked = true;   // in the next render (the live run only; a saved run keeps the state it was saved with)
};

struct Run {
    QString label;    // the user's name for it ("wait 3 s"); empty = the folder's name
    QString folder;   // the folder's last name only
    QString when;     // ISO date and time of the check or render
    QString source;   // "check" or "render"
    QString file;     // the file it is kept in; empty while unsaved
    double shiftLimit = NAN, sharpLimit = NAN, warpLimit = NAN;
    QVector<Point> pts;

    bool empty() const { return pts.isEmpty(); }
    QString title() const;      // label, else the folder's name
    double interval() const;    // the median time between shots, seconds; NaN when unknown
    QJsonObject toJson() const;
    static Run fromJson(const QJsonObject& o);
};

QString runsFolder();                       // where the runs are kept
bool saveRun(Run& r);                       // into runsFolder() (sets r.file the first time); keeps the newest 300
bool loadRun(const QString& file, Run& r);
QList<Run> savedRuns();                     // newest first

// One stack's measures of vibration, for the comparison table
struct Summary {
    int frames = 0;
    double interval = NAN;
    QVector<double> shift, sharpDev, warp;   // per frame: px off the usual step; sharpness lost against the neighbours, % (0 when as sharp or sharper); warp px
    int nShifted = 0, nSoft = 0, nWarped = 0;
};
Summary summarize(const Run& r);
double median(QVector<double> v);
double percentile(QVector<double> v, double p);
// Mann-Whitney U test, two-sided: the chance that the two sets of values come from one distribution (normal
// approximation with the tie correction; NaN with fewer than 5 values on either side)
double mannWhitneyP(const QVector<double>& a, const QVector<double>& b);

// ---------------------------------------------------------------------------------------------------------------
// The three panels, one under the other on one shot axis
class Plot : public QWidget {
    Q_OBJECT
public:
    explicit Plot(QWidget* parent = nullptr);
    void setColours(const Colours& c) { col_ = c; update(); }
    void setRun(const Run* run);   // the live run (owned by the window); nullptr = none
    void setReference(const Run* ref);
    const QSet<int>& selection() const { return sel_; }   // indexes into the run's points
    void setSelection(const QSet<int>& s);
    void resetZoom();
    void testHover(int k);   // developer aid: the mouse over point k (a picture of the popup)
    QSize sizeHint() const override { return {1000, 620}; }
    QSize minimumSizeHint() const override { return {520, 360}; }

signals:
    void pointClicked(int k);            // show this frame
    void toggleTick(QList<int> ks);      // double-click: drop it, or tick it again
    void dropRequested(QList<int> ks, bool tick);
    void selectionChanged();

protected:
    void paintEvent(QPaintEvent*) override;
    void mouseMoveEvent(QMouseEvent* e) override;
    void mousePressEvent(QMouseEvent* e) override;
    void mouseReleaseEvent(QMouseEvent* e) override;
    void mouseDoubleClickEvent(QMouseEvent* e) override;
    void wheelEvent(QWheelEvent* e) override;
    void leaveEvent(QEvent*) override;
    void keyPressEvent(QKeyEvent* e) override;
    void contextMenuEvent(QContextMenuEvent* e) override;

private:
    struct Panel {
        QString title, unit;
        QRectF area;          // the plotting area
        double y0 = 0, y1 = 1;
        double limit = NAN;   // the flag's limit, a dashed line
        bool below = false;   // flagged under the limit (sharpness) rather than over it
        QColor limitColour;
        int which = 0;        // 0 shift, 1 sharpness, 2 warp
    };
    double value(const Point& p, int which) const;
    void layoutPanels();
    double xOf(double shot) const;
    double shotAt(double x) const;
    double yOf(const Panel& p, double v) const;
    int nearest(const QPointF& pos) const;   // the point under the mouse's column, -1 for none
    QColor pointColour(const Point& p) const;
    void paintPanel(QPainter& g, const Panel& p);
    void paintTip(QPainter& g);

    const Run* run_ = nullptr;
    const Run* ref_ = nullptr;
    Colours col_;
    Panel panels_[3];
    double xMin_ = 0, xMax_ = 1;     // the shots shown (zoom)
    double fullMin_ = 0, fullMax_ = 1;
    int hover_ = -1;
    QPointF mouse_;
    QSet<int> sel_;
    int anchor_ = -1;
    bool dragging_ = false, panning_ = false;
    QPointF pressAt_;
    double panFrom_ = 0;
    QRectF plotBox_;   // all three panels' columns
};

// ---------------------------------------------------------------------------------------------------------------
class Window : public QWidget {
    Q_OBJECT
public:
    explicit Window(const Colours& c, QWidget* parent = nullptr);
    void setLive(const Run& run);      // a new check or render, or the same one relabelled
    void clearLive();
    void setTicked(const QVector<char>& ticked);   // the list's ticks, per point
    const Run& live() const { return live_; }
    // developer aids (--check-test): pick the i-th entry under Compare with; hover a point; the table as text
    void testCompare(int i);
    void testHover(int k) { plot_->testHover(k); }
    QString testTable() const;

signals:
    void showFrame(int k);
    void setTicks(QList<int> ks, bool tick);   // the main window unticks / ticks those rows
    void liveRenamed(QString label);

private:
    void refreshRuns();
    void compareWith(int comboIndex);
    void updateTable();
    void updateHeader();
    void updateButtons();
    void savePicture();
    void exportCsv();

    Colours col_;
    Run live_;
    Run ref_;
    QList<Run> saved_;
    Plot* plot_;
    QLineEdit* label_;
    QLabel* info_;
    QComboBox* compare_;
    QTableWidget* table_;
    QLabel* verdict_;
    QPushButton* drop_;
    QPushButton* tick_;
};

}  // namespace framegraph
