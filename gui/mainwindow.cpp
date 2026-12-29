#include "mainwindow.h"
#include "crashdump.h"
#include "prefs.h"
#include "stackcore/frame_flags.h"

#include <QActionGroup>
#include <QApplication>
#include <QClipboard>
#include <QCloseEvent>
#include <QCollator>
#include <QCryptographicHash>
#include <QSignalBlocker>
#include <QDesktopServices>
#include <QDialog>
#include <QDialogButtonBox>
#include <QDir>
#include <QDockWidget>
#include <QEventLoop>
#include <QDragEnterEvent>
#include <QDropEvent>
#include <QFileDialog>
#include <QFileInfo>
#include <QFormLayout>
#include <QGridLayout>
#include <QFrame>
#include <QHBoxLayout>
#include <QImageReader>
#include <QImageWriter>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QMimeData>
#include <QScrollArea>
#include <QShortcut>
#include <QSplitter>
#include <QStatusBar>
#include <QTabWidget>
#include <QDateTime>
#include <QTextBlock>
#include <QTextBrowser>
#include <QToolBar>
#include <QMouseEvent>
#include <QToolButton>
#include <tuple>
#include <QUrl>
#include <QVBoxLayout>

#include <algorithm>
#include <cmath>

#include <QGuiApplication>
#include <QProcess>
#include <QScreen>
#include <QStandardPaths>

#include "diaglog.h"
#include "dustdialog.h"
#include "stackcore/tiff.h"
#include "version.h"

using namespace stackcore;

static const double kDeg = 180.0 / 3.14159265358979323846;
// The first kStdOutputs are always in the Render panel and ticked to begin with. The others are extra outputs: each is
// offered in the panel (and among the composite's methods) once it is ticked in Preferences > General.
static const char* kOutputs[] = {"B", "C", "CBn", "Cn", "Cx", "Cd", "Cg", "Cg2", "H", "A", "B0", "CB"};
static const int kNumOutputs = 12, kStdOutputs = 3;
static const char* kOutputHelp[] = {
    "B: depth map. Each pixel from the frame where it is sharpest, with a short fade between neighbouring frames. Cleanest tones.",
    "C: Laplacian pyramid. Per-detail selection across all frames. Most detail; see Smoothing for its noise.",
    "CBn: pyramid detail only where it is above the noise and agrees with the depth map, B elsewhere.",
    "Cn: noise-aware pyramid. C where the detail is above the noise, B elsewhere.",
    "Cx: CBn with the finer level's support in place of the dominance test: where C's choice disagrees with the depth map it\n"
    "stays only if the level below chose the same frame. Against the glow of defocused highlights.",
    "Cd: pyramid locked to B's depth at the fine levels (against glints from other depths).",
    "Cg: pyramid with coarse levels from B (against glare from defocused highlights).",
    "Cg2: Cg with one more coarse level from B.",
    "H: luma from CBn, chroma from B.",
    "A: focus-weighted average of all frames. Smooth, soft.",
    "B0: raw per-pixel argmax of the focus measure (unregularised B).",
    "CB: CBn without the noise rule: flat areas keep C's grain."};
static const int kMaxRecent = 8;
// the colours of the list's flags and of the toolbar's Drop buttons: shifted, soft, warped
static const QColor kShiftedColor(230, 80, 80), kSoftColor(235, 160, 40), kWarpedColor(170, 130, 255);
// a row of the frame list that is the dust map in use (a file of the open folder): listed, grey, never stacked
static const int kDustRowRole = Qt::UserRole + 1;
// a frame row flagged shifted: how far its step lay from the stack's usual one when it was last measured (QPointF, px)
static const int kJumpRole = Qt::UserRole + 2;

namespace {
// Text that comes from outside the program (a release's notes): markdown without HTML, no picture or other file is
// fetched for it (a picture's address may name another computer), and only https links open.
class NotesBrowser : public QTextBrowser {
public:
    explicit NotesBrowser(const QString& markdown) {
        setOpenLinks(false);
        setOpenExternalLinks(false);
        document()->setMarkdown(markdown, QTextDocument::MarkdownFeatures(QTextDocument::MarkdownDialectGitHub) | QTextDocument::MarkdownNoHTML);
        connect(this, &QTextBrowser::anchorClicked, this, [](const QUrl& u) { if (u.scheme() == "https") QDesktopServices::openUrl(u); });
    }
    // (a value that is not null: left without one, the document reads the address as a file itself)
    QVariant loadResource(int type, const QUrl&) override {
        if (type == QTextDocument::ImageResource) { QImage none(1, 1, QImage::Format_ARGB32); none.fill(Qt::transparent); return none; }
        return QByteArray("");
    }
};

// A folder in Explorer. With the separator at its end the path can only be the folder: without it Windows would
// start a program of the same name that sits beside it ("stack_stacker.cmd" beside "stack_stacker").
void openFolderInExplorer(const QString& dir) {
    QDesktopServices::openUrl(QUrl::fromLocalFile(QDir::cleanPath(QDir(dir).absolutePath()) + "/"));
}

// The wheel changes a setting only when that setting has the keyboard focus (it was clicked or tabbed to). With the
// pointer merely over a list or a number, scrolling the panel changed that setting without a word: Output went to
// Half resolution that way. Without the focus the wheel goes on to whatever is behind (the panel scrolls).
class WheelGuard : public QObject {
public:
    using QObject::QObject;
    bool eventFilter(QObject* o, QEvent* e) override {
        if (e->type() != QEvent::Wheel) return false;
        QWidget* w = qobject_cast<QWidget*>(o);
        if (!w || w->hasFocus()) return false;
        e->ignore();
        return true;
    }
};
void guardWheel(QWidget* root) {
    static WheelGuard* guard = new WheelGuard(qApp);
    for (QWidget* w : root->findChildren<QWidget*>())
        if (qobject_cast<QComboBox*>(w) || qobject_cast<QAbstractSpinBox*>(w) || qobject_cast<QSlider*>(w)) {
            w->setFocusPolicy(Qt::StrongFocus);   // (the default, WheelFocus, takes the focus with the wheel itself)
            w->installEventFilter(guard);
        }
}
}

MainWindow::MainWindow(QWidget* parent) : QMainWindow(parent) {
    setWindowTitle(QString("xLamina %1").arg(XLAMINA_VERSION));
    {   // the first start's size, inside the screen it opens on (1500 x 950 put the tabs and the status bar below a laptop's screen)
        const QRect avail = QGuiApplication::primaryScreen() ? QGuiApplication::primaryScreen()->availableGeometry() : QRect(0, 0, 1500, 950);
        resize(std::min(1500, avail.width() - 40), std::min(950, avail.height() - 60));
    }
    setAcceptDrops(true);
    gpus_ = enumerateGpus();
    buildMenus();
    buildUi();
    loadSettings();
    connect(&worker_, &Worker::progress, this, &MainWindow::onProgress);
    connect(worker_.player(), &LivePlayer::previewReady, this, &MainWindow::onPreview);   // converted off the GUI thread
    connect(worker_.player(), &LivePlayer::view, this, &MainWindow::onLiveView);   // paced, in stack order (0.6.32)
    if ((stackcore::test_env("XLAMINA_LOG_VIEWS") != nullptr)) connect(worker_.player(), &LivePlayer::passStats, this, &MainWindow::onLog);   // developer aid
    connect(view_, &ImageView::viewChanged, this, &MainWindow::updateViewWindow);
    connect(view_, &ImageView::measured, this, [this](QString len) {
        note(QString("Measured: %1 (%2 line%3 on the image; View > Clear measurements removes them)").arg(len).arg(view_->measureCount()).arg(view_->measureCount() == 1 ? "" : "s"), 10000);
    });
    connect(fov_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double) { applyViewScale(); });
    view_->setScaleBar(appSettings().value("ui/scaleBar", true).toBool());
    liveView_->setScaleBar(appSettings().value("ui/scaleBar", true).toBool());
    setUnits(appSettings().value("ui/measureUnit", 0).toInt(), appSettings().value("ui/barUnit", 0).toInt());
    for (ImageView* v : {view_, liveView_}) connect(v, &ImageView::barUnitChanged, this, [this](int u) { setUnits(view_->measureUnit(), u); });
    // the engine asks, from its threads, what part of the frame to render for each live view (0.6.33)
    worker_.setViewWindowProvider([this](int W, int H) {
        QRectF f;
        double span;
        size_t maxPx;
        {
            std::lock_guard<std::mutex> lk(viewWinM_);
            f = viewFrac_;
            span = viewSpan_;
            maxPx = viewMaxPx_;
        }
        stackcore::ViewWindow w;
        if (f.width() <= 0 || f.height() <= 0 || span <= 0) return w;   // nothing on show yet: the whole frame, as large as the buffer holds
        // The frame's pixels per pixel of the screen, as the view draws it now: the engine makes the view on the
        // screen's own grid (each of its pixels the mean of the frame's it covers), so it is drawn one to one. Above
        // 100 % the frame's own pixels are all there is. (Before: every n-th pixel, n a whole number taken from the
        // viewport's width: finer than the screen when the height set the fit, half as fine as it between 50 and 67 %.)
        const double s = std::max(1.0, W / span);
        w.down = std::max(1, (int)std::floor(s));
        // a margin of a fifth around the visible part, so a small pan does not show the edge of the crop; without it
        // when the two together are more than the buffer holds
        for (double m : {0.2, 0.0}) {
            double mx = f.width() * m, my = f.height() * m;
            double x0 = std::max(0.0, f.x() - mx), y0 = std::max(0.0, f.y() - my);
            double x1 = std::min(1.0, f.x() + f.width() + mx), y1 = std::min(1.0, f.y() + f.height() + my);
            w.x0 = (int)std::floor(x0 * W);
            w.y0 = (int)std::floor(y0 * H);
            w.w = std::max(1, (int)std::ceil((x1 - x0) * W));
            w.h = std::max(1, (int)std::ceil((y1 - y0) * H));
            w.pw = std::max(1, (int)std::lround(w.w / s));
            w.ph = std::max(1, (int)std::lround(w.h / s));
            if ((size_t)w.pw * w.ph <= maxPx) break;
        }
        return w;
    });
    connect(&worker_, &Worker::logLine, this, &MainWindow::onLog);
    connect(&worker_, &Worker::finished, this, &MainWindow::onFinished);
    connect(&updater_, &Updater::available, this, &MainWindow::onUpdateAvailable);
    connect(&updater_, &Updater::upToDate, this, [this](const QString& v) {
        if (updateManual_) {
            // a build installed by hand runs ahead of the releases ("0.6.29 is the latest" while running 0.6.33)
            QString msg = Updater::compareVersions(v, XLAMINA_VERSION) < 0
                              ? QString("You are running xLamina %1, newer than the latest release (%2).").arg(XLAMINA_VERSION, v)
                              : QString("xLamina %1 is up to date: %1 is the latest release.").arg(v);
            QMessageBox::information(this, "Check for updates", msg);
        }
        updateManual_ = false;
    });
    connect(&updater_, &Updater::failed, this, [this](const QString& why) {
        if (updateDlg_) return;   // the dialog shows its own download failures
        if (updateManual_) QMessageBox::warning(this, "Check for updates", why);
        else onLog("Update check: " + why);
        updateManual_ = false;
    });
    if (appSettings().value("updates/auto", true).toBool()) QTimer::singleShot(2500, this, [this] { if (!updater_.busy()) updater_.check(); });
    // a PC that cannot render is told so at the start, not at the first Render (not modal: unattended runs go on)
    QTimer::singleShot(400, this, [this] {
        // the GPUs a render would use: those ticked in Preferences > Performance (none = all). A card named in the
        // settings that is no longer in the PC is not ticked there, so it is not a reason to say "cannot render"
        const QList<int> sel = perfFromUi().gpus;
        QString gp = QString::fromStdString(stackcore::gpu_problem(std::vector<int>(sel.begin(), sel.end())));
        if (gp.isEmpty()) return;
        onLog(gp);
        QMessageBox* box = new QMessageBox(QMessageBox::Warning, "xLamina", gp + "\n\nFrames can still be opened and compared, but not rendered.", QMessageBox::Ok, this);
        box->setAttribute(Qt::WA_DeleteOnClose);
        box->show();
    });
    // a render that never finished last time (the program closed by itself, froze and was ended, or the PC went
    // down): said once at the next start, with the way to send the details (not modal: unattended runs go on)
#ifdef XLAMINA_TEST_HOOKS
    // test aid, XLAMINA_OPEN_SWEEP=DIR: that sweep folder is opened in the compare window (the log says what was taken)
    if (const QString sw = testEnv("XLAMINA_OPEN_SWEEP"); !sw.isEmpty()) QTimer::singleShot(1500, this, [this, sw] { twoUp(); twoUp_->openSweep(sw); });
#endif
    QTimer::singleShot(900, this, [this] {
        const QString u = DiagLog::takeUnfinished();
        const QString c = CrashDump::takeLast();   // what the program wrote down when it closed on an error (crashdump.h)
        if (u.isEmpty() && c.isEmpty()) return;
        if (!c.isEmpty()) {
            onLog("Last time xLamina closed on an error.");
            DiagLog::write("the previous session closed on an error:\n" + c);
        }
        if (!u.isEmpty()) {
            onLog("Last time: " + u);
            DiagLog::write("the previous session did not finish: " + u);
        }
        const QString text = c.isEmpty() ? QString("xLamina did not finish its last job:\n%1.\n\nIf it closed by itself or stopped responding, "
                                                   "Save a report puts the details in one file to send.").arg(u)
                             : u.isEmpty() ? QString("xLamina closed on an error last time.\n\nSave a report puts the details in one file to send.")
                                           : QString("xLamina closed on an error during its last job:\n%1.\n\nSave a report puts the details in one file to send.").arg(u);
        QMessageBox* box = new QMessageBox(QMessageBox::Information, "xLamina", text, QMessageBox::Ok, this);
        QPushButton* rep = box->addButton("Save a report…", QMessageBox::ActionRole);
        connect(rep, &QPushButton::clicked, this, [this] { reportProblem(); });
        box->setAttribute(Qt::WA_DeleteOnClose);
        box->show();
    });
    connect(&thumbs_, &ThumbLoader::thumbnail, this, &MainWindow::onThumbnail);
    connect(&frameLoader_, &ThumbLoader::thumbnail, this, &MainWindow::onFullFrame);
    connect(&compareLoader_, &ThumbLoader::thumbnail, this, &MainWindow::onComparison);
    tick_.setInterval(250);
    connect(&tick_, &QTimer::timeout, this, [this] { setStage(stageLine()); });
    connect(&worker_, &Worker::notice, this, [this](QString what) {
        if (bench_ && bench_->running()) return;
        jobNotice_ = what;   // the latest stands for the earlier ones ("in 3 strips" after "in 2 strips")
        setStage(stageLine());
    });
    listTick_.setInterval(250);
    connect(&listTick_, &QTimer::timeout, this, [this] {
        if (liveItem_ == markedItem_) return;
        if (markedItem_) markedItem_->setBackground(QBrush());
        markedItem_ = liveItem_;
        if (markedItem_) {
            markedItem_->setBackground(QColor(70, 130, 170, 90));   // a calm blue-grey, unlike the selection
            frameList_->scrollToItem(markedItem_, QAbstractItemView::EnsureVisible);
        }
    });
    QStringList g;
    for (const GpuInfo& gi : gpus_) g << QString("%1 (%2 GB)").arg(QString(gi.name).remove("NVIDIA ").remove("GeForce ")).arg(gi.memory / 1073741824.0, 0, 'f', 0);
    statusBar()->showMessage(gpus_.isEmpty() ? "No CUDA GPU found: rendering is not possible on this machine."
                                             : QString("%1 GPU%2: %3. Drop a folder of frames here.").arg(gpus_.size()).arg(gpus_.size() == 1 ? "" : "s").arg(g.join(", ")));
}

QImage MainWindow::forDisplay(QImage img) const {
    if (!colorSpace_.isValid() || img.isNull()) return img;
    img.setColorSpace(colorSpace_);
    img.convertToColorSpace(QColorSpace::SRgb);
    return img;
}

// ----------------------------------------------------------------------------- menus

void MainWindow::buildMenus() {
    QMenu* file = menuBar()->addMenu("&File");
    QAction* open = file->addAction("&Open…", QKeySequence::Open, this, &MainWindow::chooseFolder);
    open->setStatusTip("Browse to the photos: select one to open its whole folder, or several to stack only those (or drop them onto the window).");
    QAction* openF = file->addAction("Open a whole &folder…", QKeySequence("Ctrl+Shift+O"), this, [this] {
        const QString d = QFileDialog::getExistingDirectory(this, "Folder with the stack's frames (its photos are not listed here)", folder_.isEmpty() ? recent_.value(0) : folder_);
        if (!d.isEmpty()) openFolder(d);
    });
    openF->setStatusTip("Choose a folder by its name; every photo in it is opened. This window lists folders only.");
    recentMenu_ = file->addMenu("Open &recent");
    batchAct_ = file->addAction("&Batch render…", QKeySequence("Ctrl+Shift+B"), this, &MainWindow::batch);
    batchAct_->setStatusTip("Queue several folders and render them one after the other with the current settings.");
    file->addSeparator();
    QAction* prefs = file->addAction("&Preferences…", QKeySequence("Ctrl+,"), this, &MainWindow::preferences);
    prefs->setStatusTip("Theme, updates, developer controls, the hardware settings, and this machine's details.");
    file->addSeparator();
    QAction* dustAct = file->addAction("Set &dust map…", this, [this] { chooseDustMap(); });
    dustAct->setStatusTip("A photograph of a white background: the dust it shows is taken out of every frame before stacking (no dust trails).");
    file->addSeparator();
    QAction* cmp = file->addAction("Add &comparison image…", QKeySequence("Ctrl+I"), this, &MainWindow::addComparison);
    cmp->setStatusTip("Load another stacker's output (TIFF, JPEG, PNG) as a tab, to flip against xLamina's at the same zoom.");
    saveAct_ = file->addAction("&Save as…", QKeySequence::Save, this, &MainWindow::saveCurrent);
    saveAct_->setEnabled(false);
    // (Ctrl+E, for Explorer: it shared Ctrl+Shift+O with Open a whole folder, and a key with two meanings does neither)
    openOutAct_ = file->addAction("Open output &folder", QKeySequence("Ctrl+E"), this, &MainWindow::openOutputFolder);
    openOutAct_->setEnabled(false);
    file->addSeparator();
    file->addAction("&Quit", QKeySequence("Ctrl+Q"), this, &QWidget::close);

    QMenu* render = menuBar()->addMenu("&Render");
    render->setToolTipsVisible(true);   // (the Drop, Tick and Sort entries have tooltips, which a menu does not show unless told to)
    renderAct_ = render->addAction("&Render", QKeySequence("F5"), this, &MainWindow::render);
    renderAct_->setShortcuts({QKeySequence("F5"), QKeySequence("Ctrl+R")});
    cancelAct_ = render->addAction("&Cancel", QKeySequence("Esc"), this, &MainWindow::cancel);
    cancelAct_->setEnabled(false);
    render->addSeparator();
    checkAct_ = render->addAction("Chec&k frames", QKeySequence("F6"), this, &MainWindow::checkFrames);
    checkAct_->setToolTip("Find the shifted, soft and warped frames without rendering: the ticked frames are aligned and coloured in the list,\n"
                          "and Drop shifted / soft / warped untick them. Seconds, not a render; the Render that follows does not align again.\n"
                          "The toolbar button is filled while a ticked frame has not been checked.");
    graphAct_ = render->addAction("Frame &graph", QKeySequence("F7"), this, &MainWindow::frameGraph);
    graphAct_->setEnabled(false);
    graphAct_->setToolTip("Each frame's shift, sharpness and warp against its shot number, in the list's colours.\n"
                          "Frames can be dropped on the graph, and the stack set against another one (another wait between shots).");
    dropShifted_ = render->addAction("Drop s&hifted frames", this, &MainWindow::dropShifted);
    dropShifted_->setEnabled(false);
    dropShifted_->setToolTip("Untick the frames in red: the shift from the previous frame is an outlier (the stage moved); then Render again.");
    dropSoft_ = render->addAction("Drop s&oft frames", this, &MainWindow::dropSoft);
    dropSoft_->setEnabled(false);
    dropSoft_->setToolTip("Untick the frames in amber: the focus energy fell under the neighbours' (blurred during the exposure); then Render again.");
    dropWarped_ = render->addAction("Drop &warped frames", this, &MainWindow::dropWarped);
    dropWarped_->setEnabled(false);
    dropWarped_->setToolTip("Untick the frames in violet: their rolling-shutter displacement from band to band is far above the stack's\n"
                            "(shaken during the readout, beyond what Correct rolling-shutter warp can put back); then Render again.");
    tickAll_ = render->addAction("&Tick all frames", this, &MainWindow::tickAllFrames);
    tickAll_->setToolTip("Tick every frame in the list again (after dropping frames, or to start over).");
    render->addSeparator();
    // the list's own Undo: a row dragged by accident, a sort, rows removed, ticks (the text fields keep Ctrl+Z for
    // themselves while one of them has the keyboard)
    undoList_ = render->addAction("&Undo the last change to the frame list", this, [this] { stepList(false); });
    undoList_->setShortcut(QKeySequence::Undo);
    undoList_->setToolTip("Puts the frame list back as it was before the last change to it: a row moved, a sort, rows removed, ticks.");
    undoList_->setEnabled(false);
    redoList_ = render->addAction("Re&do it", this, [this] { stepList(true); });
    redoList_->setShortcuts({QKeySequence(Qt::CTRL | Qt::Key_Y), QKeySequence(Qt::CTRL | Qt::SHIFT | Qt::Key_Z)});
    redoList_->setEnabled(false);
    render->addSeparator();
    // the list is the stack order ("more options for sorting frames. By time taken, alphabetical")
    sortName_ = render->addAction("Sort frames by &name", this, [this] { sortFrames(false); });
    sortName_->setToolTip("Order the list, and so the stack, by file name (numbers in order: IMG_9 before IMG_10).");
    sortTime_ = render->addAction("Sort frames by time ta&ken", this, [this] { sortFrames(true); });
    sortTime_->setToolTip("Order the list by the capture time in each file's EXIF (DateTimeOriginal with its sub-seconds).\n"
                          "A file without one (a JPEG, or a TIFF saved without EXIF) takes its modification time.");
    render->addSeparator();
    render->addAction("Reset settings to &defaults", this, &MainWindow::resetSettings);

    QMenu* view = menuBar()->addMenu("&View");
    view->addAction("&Fit", QKeySequence("Ctrl+0"), this, [this] { view_->fit(); });
    view->addAction("&1:1", QKeySequence("Ctrl+1"), this, [this] { view_->actualSize(); });
    view->addSeparator();
    {
        QAction* bar = view->addAction("&Scale bar");
        bar->setCheckable(true);
        bar->setChecked(appSettings().value("ui/scaleBar", true).toBool());
        bar->setStatusTip("A scale bar in the corner of the image, from the Field of view setting. Nothing is drawn while that is unknown.");
        connect(bar, &QAction::toggled, this, [this](bool on) {
            appSettings().setValue("ui/scaleBar", on);
            view_->setScaleBar(on);
            liveView_->setScaleBar(on);
            if (twoUp_) twoUp_->setScaleBar(on);
        });
        measureAct_ = view->addAction("&Measure");
        measureAct_->setCheckable(true);
        measureAct_->setShortcut(QKeySequence("M"));
        measureAct_->setToolTip("Measure: drag a line on the image and its length is written beside it (M).\n"
                                "Shift keeps the line level, upright or at 45°. The middle or right button pans.");
        connect(measureAct_, &QAction::toggled, this, [this](bool on) {
            view_->setMeasure(on);
            if (on) note(fov_->value() > 0 ? "Measure: drag a line on the image. Shift keeps it level or upright; the right button pans; Backspace removes the last line."
                                                              : "Measure: lengths are in pixels until Field of view is set in the Render panel.", 10000);
        });
        view->addAction("&Clear measurements", this, [this] { view_->clearMeasures(); });
        // the units, one choice for the measured lines and one for the scale bar
        static const char* names[ImageView::UnitCount] = {"&Automatic (µm or mm)", "&Pixels", "Micro&metres (µm)", "M&illimetres (mm)", "&Centimetres (cm)"};
        for (int which = 0; which < 2; ++which) {
            QMenu* m = view->addMenu(which == 0 ? "Measure &in" : "Scale &bar in");
            m->setToolTipsVisible(true);
            QActionGroup* grp = new QActionGroup(m);
            for (int u = 0; u < ImageView::UnitCount; ++u) {
                QAction* a = m->addAction(names[u]);
                a->setCheckable(true);
                a->setToolTip(u == ImageView::UnitPx ? "Pixels of the image; needs no Field of view" : "Needs Field of view in the Render panel; pixels are shown until it is set");
                grp->addAction(a);
                (which == 0 ? measureUnitActs_ : barUnitActs_) << a;
                connect(a, &QAction::triggered, this, [this, which, u] { setUnits(which == 0 ? u : view_->measureUnit(), which == 1 ? u : view_->barUnit()); });
            }
        }
    }
    view->addSeparator();
    view->addAction("&Next image", QKeySequence("PgDown"), this, [this] { stepOutput(1); });
    view->addAction("&Previous image", QKeySequence("PgUp"), this, [this] { stepOutput(-1); });
    view->addSeparator();
    QMenu* theme = view->addMenu("&Theme");
    QActionGroup* tg = new QActionGroup(this);
    for (auto [name, key] : std::initializer_list<std::pair<const char*, const char*>>{{"&Dark", "dark"}, {"&Light", "light"}, {"&System (after restart)", "system"}}) {
        QAction* a = theme->addAction(name);
        a->setCheckable(true);
        a->setData(key);
        tg->addAction(a);
        connect(a, &QAction::triggered, this, [this, k = QString(key)] { setTheme(k); });
    }
    theme->setProperty("group", QVariant::fromValue((QObject*)tg));
    view->addSeparator();
    devAct_ = view->addAction("&Developer controls");
    devAct_->setCheckable(true);
    devAct_->setStatusTip("Show the Advanced depth / composition group, the C and B radii, the extra outputs, and the depth map as a tab.");
    connect(devAct_, &QAction::toggled, this, &MainWindow::setDeveloper);
    // the panels (filled in buildUi, after the docks exist)
    view->addSeparator()->setObjectName("panels");

    QMenu* cmpMenu = menuBar()->addMenu("&Compare");
    QAction* two = cmpMenu->addAction("&Compare window…", QKeySequence("Ctrl+2"), this, &MainWindow::twoUp);
    two->setStatusTip("Two to four images side by side with one pan and zoom: this render's outputs, comparison images, sweep variants. Space flips the first two.");
    QAction* run = cmpMenu->addAction("&Run sweep…", QKeySequence("Ctrl+Shift+R"), this, &MainWindow::runSweep);
    run->setStatusTip("Render B with several settings at once: one alignment, one pass 1 per group, a B per combination; then compare them side by side.");
    QAction* sweep = cmpMenu->addAction("Open &sweep folder…", QKeySequence("Ctrl+Shift+W"), this, &MainWindow::openSweep);
    sweep->setStatusTip("A folder written by a sweep: its B variants, with their options, into the compare window.");

    QMenu* tools = menuBar()->addMenu("&Tools");
    QAction* bench = tools->addAction("&Benchmark…", QKeySequence("Ctrl+B"), this, &MainWindow::benchmark);
    bench->setStatusTip("Time the engine under different hardware settings and apply the fastest.");
    tools->addSeparator();
    tools->addAction("Copy &log", this, [this] { QApplication::clipboard()->setText(log_->toPlainText()); note("Log copied.", 3000); });
    tools->addAction("Copy &geometry report", this, [this] { QApplication::clipboard()->setText(geoFull_.isEmpty() ? geometry_->text() : geoFull_); note("Geometry report copied.", 3000); });
    tools->addAction("Copy report.&json", this, [this] {
        if (result_) { QApplication::clipboard()->setText(result_->reportJson); note("report.json copied.", 3000); }
    });

    QMenu* help = menuBar()->addMenu("&Help");
    QAction* man = help->addAction("&Manual", QKeySequence::HelpContents, this, [this] { openManual(); });
    man->setStatusTip("The illustrated manual, in the browser: every panel and control, searchable (F1).");
    QAction* news = help->addAction("What's &new…", this, &MainWindow::whatsNew);
    news->setStatusTip("What changed in each version, the newest first.");
    help->addSeparator();
    QAction* chk = help->addAction("Check for &updates…", this, &MainWindow::checkForUpdates);
    chk->setStatusTip("Ask GitHub for the latest release; a newer one can be installed from here and xLamina restarts.");
    autoUpdateAct_ = help->addAction("Check for updates at &start");
    autoUpdateAct_->setCheckable(true);
    autoUpdateAct_->setChecked(appSettings().value("updates/auto", true).toBool());
    autoUpdateAct_->setStatusTip("A few seconds after xLamina starts, ask GitHub once; a newer release lights the Update button.");
    connect(autoUpdateAct_, &QAction::toggled, this, [](bool on) { appSettings().setValue("updates/auto", on); });
    help->addSeparator();
    QAction* rep = help->addAction("&Report a problem…", this, [this] { reportProblem(); });
    rep->setStatusTip("Save one file to send: the logs, this PC's details and the settings. No images.");
    QAction* logs = help->addAction("Open the &log folder", this, [this] { openFolderInExplorer(DiagLog::dir()); });
    logs->setStatusTip("The log files xLamina keeps: one per session, the last ten.");
    help->addSeparator();
    help->addAction("&About xLamina", this, &MainWindow::about);
}

// ----------------------------------------------------------------------------- the window

// A setting's name in a form shows its setting's tooltip. Without one of its own it showed the tooltip of the
// group box around it, which read as if it belonged to the setting pointed at.
// Check frames in the toolbar. filled = a ticked frame has not been checked yet; outlined (done) = the list's flags
// cover every ticked frame. The outlined text and the greyed look follow the theme (pale purple on a light window
// was hard to read).
static QString checkButtonStyle() {
    const bool dark = QApplication::palette().color(QPalette::Window).lightness() < 128;
    return QString("QToolButton { background: #7a2fc9; color: white; border: 1px solid #b89af0; border-radius: 4px; padding: 3px 12px; font-weight: 600; }"
                   "QToolButton:hover { background: #8f47dc; }"
                   "QToolButton:pressed { background: #5d1fa0; }"
                   "QToolButton[done=\"true\"] { background: transparent; color: %1; border-color: #9a6fe0; font-weight: normal; }"
                   "QToolButton[done=\"true\"]:hover { background: #7a2fc9; color: white; }"
                   "QToolButton:disabled { background: %2; color: %3; border-color: %4; }")
        .arg(dark ? "#b89af0" : "#6a2fc0", dark ? "#4a4a4a" : "#dcdcdc", dark ? "#9a9a9a" : "#8c8c8c", dark ? "#3a3a3a" : "#c8c8c8");
}

static void tipsOnLabels(QWidget* root) {
    if (!root) return;
    for (QFormLayout* f : root->findChildren<QFormLayout*>())
        for (int r = 0; r < f->rowCount(); ++r) {
            QLayoutItem* li = f->itemAt(r, QFormLayout::LabelRole);
            QLayoutItem* fi = f->itemAt(r, QFormLayout::FieldRole);
            QWidget* label = li ? li->widget() : nullptr;
            QWidget* field = fi ? fi->widget() : nullptr;
            if (label && field && label->toolTip().isEmpty() && !field->toolTip().isEmpty()) label->setToolTip(field->toolTip());
        }
}

void MainWindow::buildUi() {
    // ---- toolbar
    QToolBar* tb = addToolBar("Main");
    tb->setObjectName("toolbar");
    tb->setMovable(false);
    tb->setToolButtonStyle(Qt::ToolButtonTextOnly);
    // Open: where every session starts. Outlined and a size above the plain toolbar entries, a size below Render
    QPushButton* openBtn = new QPushButton("Open…");
    openBtn->setObjectName("openButton");
    openBtn->setToolTip("Browse to the photos (Ctrl+O): select one to open its whole folder,\nor several to stack only those.");
    openBtn->setCursor(Qt::PointingHandCursor);
    openBtn->setMinimumSize(96, 31);
    openBtn->setStyleSheet("QPushButton { background: transparent; border: 1px solid #7a2fc9; border-radius: 5px; "
                           "padding: 4px 18px; font-size: 10pt; }"
                           "QPushButton:hover { background: #7a2fc9; color: white; }"
                           "QPushButton:pressed { background: #5d1fa0; color: white; }");
    connect(openBtn, &QPushButton::clicked, this, &MainWindow::chooseFolder);
    tb->addWidget(openBtn);
    tb->addSeparator();
    renderBtn_ = new QPushButton("Render");
    renderBtn_->setDefault(true);
    renderBtn_->setToolTip("Align and fuse the ticked frames (F5)");
    // the one button everything leads to: larger than its neighbours, filled, and it answers the pointer
    renderBtn_->setCursor(Qt::PointingHandCursor);
    renderBtn_->setMinimumSize(132, 36);
    renderBtn_->setStyleSheet("QPushButton { background: #2e7d32; color: white; border: 1px solid #1b5e20; border-radius: 6px; "
                              "padding: 6px 22px; font-size: 11pt; font-weight: 600; }"
                              "QPushButton:hover { background: #3c9a41; border-color: #2e7d32; }"
                              "QPushButton:pressed { background: #1b5e20; }"
                              "QPushButton:disabled { background: #4a4a4a; color: #9a9a9a; border-color: #3a3a3a; }");
    cancelBtn_ = new QPushButton("Cancel");
    cancelBtn_->setEnabled(false);
    tb->addWidget(renderBtn_);
    tb->addWidget(cancelBtn_);
    tb->addSeparator();
    tb->addAction("Fit", [this] { view_->fit(); })->setToolTip("Fit the image in the view (Ctrl+0, or double-click)");
    tb->addAction("1:1", [this] { view_->actualSize(); })->setToolTip("One image pixel per screen pixel (Ctrl+1)");
    tb->addAction(measureAct_);
    measureUnitBox_ = new QComboBox;
    measureUnitBox_->addItems({"auto", "px", "µm", "mm", "cm"});
    measureUnitBox_->setToolTip("The unit of the measured lengths. auto = µm or mm, whichever reads best.\n"
                                "µm, mm and cm need Field of view; without it lengths are in pixels.\n"
                                "The scale bar has its own unit: click the bar, or View > Scale bar in.");
    connect(measureUnitBox_, QOverload<int>::of(&QComboBox::activated), this, [this](int u) { setUnits(u, view_->barUnit()); });
    tb->addWidget(measureUnitBox_);
    tb->addSeparator();
    // Check frames and the three Drop buttons it serves, as one outlined set. Each Drop button is filled with its
    // flag's colour in the list when there is a frame of that kind to drop, and only tinted with it until then.
    {
        QFrame* set = new QFrame;
        set->setObjectName("checkSet");
        set->setStyleSheet("QFrame#checkSet { background: transparent; border: 1px solid #9a6fe0; border-radius: 7px; }");
        QHBoxLayout* sl = new QHBoxLayout(set);
        sl->setContentsMargins(5, 3, 5, 3);
        sl->setSpacing(5);
        auto add = [&](QAction* a, const QString& style) {
            QToolButton* b = new QToolButton;
            b->setDefaultAction(a);
            b->setToolButtonStyle(Qt::ToolButtonTextOnly);
            b->setCursor(Qt::PointingHandCursor);
            b->setStyleSheet(style);
            sl->addWidget(b);
            return b;
        };
        checkBtn_ = add(checkAct_, checkButtonStyle());
        graphBtn_ = add(graphAct_, QString("QToolButton { background: transparent; border: 1px solid #9a6fe0; border-radius: 4px; padding: 3px 10px; }"
                                           "QToolButton:hover { background: #7a2fc9; color: white; }"
                                           "QToolButton:pressed { background: #5d1fa0; color: white; }"));
        graphBtn_->setText("Graph");
        graphBtn_->setToolTip("The frames' shift, sharpness and warp against the shot number (F7)");
        graphBtn_->hide();   // until a check or render has measured the frames
        auto drop = [](const QColor& c) {
            auto rgba = [&c](int a) { return QString("rgba(%1, %2, %3, %4)").arg(c.red()).arg(c.green()).arg(c.blue()).arg(a); };
            const bool light = 0.299 * c.red() + 0.587 * c.green() + 0.114 * c.blue() > 150;   // the text that reads on the fill
            return QString("QToolButton { background: %1; color: %2; border: 1px solid %3; border-radius: 4px; padding: 3px 10px; font-weight: 600; }"
                           "QToolButton:hover { background: %3; }"
                           "QToolButton:pressed { background: %4; }"
                           "QToolButton:disabled { background: %5; border-color: %6; color: %7; font-weight: normal; }")
                .arg(c.name(), light ? "#1c1c1c" : "white", c.lighter(118).name(), c.darker(125).name(), rgba(34), rgba(130), rgba(175));
        };
        add(dropShifted_, drop(kShiftedColor));
        add(dropSoft_, drop(kSoftColor));
        add(dropWarped_, drop(kWarpedColor));
        tb->addWidget(set);
    }
    tb->addSeparator();
    tb->addAction("Benchmark…", this, &MainWindow::benchmark);
    // the Update button, at the right end, shown only when a newer release exists
    QWidget* spacer = new QWidget;
    spacer->setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Preferred);
    tb->addWidget(spacer);
    updateBtn_ = new QToolButton;
    updateBtn_->setToolButtonStyle(Qt::ToolButtonTextOnly);
    updateBtn_->setStyleSheet("QToolButton { background: #7a2fc9; color: white; font-weight: bold; padding: 5px 14px; border-radius: 4px; }"
                              "QToolButton:hover { background: #9a4fe9; }");
    connect(updateBtn_, &QToolButton::clicked, this, &MainWindow::showUpdate);
    updateAct_ = tb->addWidget(updateBtn_);
    updateAct_->setVisible(false);
    connect(renderBtn_, &QPushButton::clicked, this, &MainWindow::render);
    connect(cancelBtn_, &QPushButton::clicked, this, &MainWindow::cancel);

    // ---- centre: viewer with the output tabs under it
    QWidget* centre = new QWidget;
    QVBoxLayout* cl = new QVBoxLayout(centre);
    cl->setContentsMargins(0, 0, 0, 0);
    cl->setSpacing(0);
    view_ = new ImageView;
    liveView_ = new ImageView;            // right pane while rendering: the map being built
    liveView_->setToolTip("What the render is building: the detail map (pass 1), the depth map (pass 2), the composition (pass 3)");
    split_ = new QSplitter(Qt::Horizontal);
    split_->addWidget(view_);
    split_->addWidget(liveView_);
    split_->setChildrenCollapsible(false);
    liveView_->hide();
    tabs_ = new QTabBar;
    tabs_->setExpanding(false);
    tabs_->setDrawBase(false);
    // the active output must be unmistakable: the selected tab in the accent colour, and the viewer names its image
    // colour only, no bold: a bold selected tab was wider, so stepping B -> C re-laid the whole row
    tabs_->setStyleSheet("QTabBar::tab { padding: 6px 16px; margin-right: 2px; }"
                         "QTabBar::tab:selected { background: #7a2fc9; color: white; }");
    tabs_->setToolTip("The outputs of the last render and any comparison images; PgUp / PgDown step through them at the same zoom.");
    // Compare, Retouch and Save as, centred above the view: what is done with a finished render. Compare is
    // Compare > Compare window, Retouch the same window with retouching switched on, Save as is File > Save as
    QWidget* topRow = new QWidget;
    QHBoxLayout* tl = new QHBoxLayout(topRow);
    tl->setContentsMargins(0, 4, 0, 4);
    tl->setSpacing(2);
    tl->addStretch(1);
    for (auto [label, tip, slot] : {std::tuple<const char*, const char*, void (MainWindow::*)()>{
                                        "Compare", "Two to four images side by side with one pan and zoom (Ctrl+2)", &MainWindow::twoUp},
                                    {"Retouch", "Paint one image into another in the compare window (R there)", &MainWindow::retouch},
                                    {"Save as…", "Save the image on screen: 16-bit TIFF, JPEG or PNG (Ctrl+S)", &MainWindow::saveCurrent}}) {
        QToolButton* b = new QToolButton;
        b->setText(label);
        b->setToolTip(tip);
        b->setToolButtonStyle(Qt::ToolButtonTextOnly);
        b->setStyleSheet("QToolButton { padding: 5px 18px; border: 1px solid #7a2fc9; border-radius: 4px; }"
                         "QToolButton:hover { background: #7a2fc9; color: white; }"
                         "QToolButton:disabled { border-color: #5a5a5a; color: #808080; }");
        connect(b, &QToolButton::clicked, this, slot);
        tl->addWidget(b);
        if (slot == &MainWindow::saveCurrent) {
            saveBtn_ = b;
            saveBtn_->setObjectName("saveButton");
            saveBtn_->setEnabled(false);
        }
    }
    tl->addStretch(1);
    cl->addWidget(topRow);
    cl->addWidget(split_, 1);
    // the stage and its progress bar under the view (they hid at the bottom of the Render column)
    QWidget* progRow = new QWidget;
    QHBoxLayout* prl = new QHBoxLayout(progRow);
    prl->setContentsMargins(6, 4, 6, 2);
    prl->setSpacing(10);
    stage_ = new QLabel;
    stage_->hide();                       // the text lives inside the bar (setStage); the label keeps it for the code that reads it
    progress_ = new QProgressBar;
    progress_->setRange(0, 1000);
    progress_->setValue(0);
    progress_->setMinimumHeight(24);
    progress_->setTextVisible(true);
    progress_->setAlignment(Qt::AlignCenter);
    prl->addWidget(progress_, 1);
    cl->addWidget(progRow);
    setStage("Open a folder of TIFF frames, choose the outputs, press Render.");
    cl->addWidget(tabs_);
    // the depth map's colours, under the tabs while the depth tab is on show (developer controls)
    depthBar_ = new DepthBar(false);
    depthBar_->hide();
    cl->addWidget(depthBar_);
    connect(depthBar_, &DepthBar::changed, this, [this] { setDepthStyle(depthBar_->style(), false); });
    connect(depthBar_, &DepthBar::fitRequested, this, [this] {
        if (!hasDepth()) return;
        DepthStyle st = depthStyle_;
        depthRange(result_->result.depth.data(), result_->result.depth.size(), (int)result_->align.paths.size(), st.lo, st.hi);
        setDepthStyle(st, false);
    });
    setCentralWidget(centre);
    connect(tabs_, &QTabBar::currentChanged, this, &MainWindow::showOutput);
    // a click on the tab that is already current shows its output again: after a frame was clicked in the list the
    // view holds that frame, and with one output there was no way back to it
    connect(tabs_, &QTabBar::tabBarClicked, this, [this](int i) { if (i >= 0 && i == tabs_->currentIndex()) showOutput(i); });
    tabs_->installEventFilter(this);   // the middle button closes a comparison tab (eventFilter)
    connect(view_, &ImageView::hovered, this, &MainWindow::depthHover);
    connect(view_, &ImageView::viewChanged, this, [this] { if (shownFrame() >= 0) updateDepthHighlight(); });
    connect(view_, &ImageView::clicked, this, [this](int x, int y) {
        if (!depthLayers() || view_->measuring()) return;
        const auto& R = result_->result;
        if (x < 0 || y < 0 || x >= R.w || y >= R.h) return;
        const int k = std::clamp((int)std::lround(R.depth[(size_t)y * R.w + x]), 0, (int)result_->align.paths.size() - 1);
        lockDepthFrame(k == lockedFrame_ ? -1 : k);
    });
    connect(view_, &ImageView::stepKey, this, [this](int d) { stepDepthFrame(d); });
    connect(view_, &ImageView::escapePressed, this, [this] { if (lockedFrame_ >= 0) lockDepthFrame(-1); });
    connect(view_, &ImageView::zoomChanged, this, [this](double z) { status_->setText(QString("%1 %").arg(z * 100, 0, 'f', 0)); });

    // ---- left: frames
    framesDock_ = new QDockWidget("Frames", this);
    framesDock_->setObjectName("frames");
    framesDock_->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetClosable);
    frameList_ = new QListWidget;
    frameList_->setAlternatingRowColors(true);
    frameList_->setIconSize(QSize(144, 96));
    // uniform sizes are needed for speed (without them the live view's setCurrentRow re-measures every
    // thumbnail row three times per frame: a 17 s fusion took 111 s), so every item, frame or left-out
    // file, gets the same explicit row height in openFolder; mixed heights made the rows overlap
    frameList_->setUniformItemSizes(true);
    frameList_->setDragDropMode(QAbstractItemView::InternalMove);   // drag to reorder: the list order is the stack order
    frameList_->setDefaultDropAction(Qt::MoveAction);
    frameList_->setSelectionMode(QAbstractItemView::ExtendedSelection);   // Ctrl / Shift + click: several rows to drag or remove
    frameList_->setContextMenuPolicy(Qt::CustomContextMenu);
    frameList_->setToolTip("The stack's frames, in stack order: drag to reorder, right-click for more.\n"
                           "Ctrl + click and Shift + click select several; Delete takes them out of the list (the files stay on disk).\n"
                           "Click one to see it at full resolution; greyed files are not part of the stack.");
    {
        QShortcut* del = new QShortcut(QKeySequence::Delete, frameList_);
        del->setContext(Qt::WidgetShortcut);
        connect(del, &QShortcut::activated, this, &MainWindow::removeSelectedFrames);
    }
    // the master tick under the dock's title, in line with the rows' ticks: ticked = every frame
    // in the render, clear = none, partly filled = some; a click ticks every frame unless all were ticked, then it clears them
    QWidget* framesBox = new QWidget;
    QVBoxLayout* fbl = new QVBoxLayout(framesBox);
    fbl->setContentsMargins(0, 0, 0, 0);
    fbl->setSpacing(0);
    QWidget* head = new QWidget;
    QHBoxLayout* hl = new QHBoxLayout(head);
    hl->setContentsMargins(4, 3, 4, 3);
    allFrames_ = new QCheckBox("All frames");
    allFrames_->setTristate(true);
    allFrames_->setToolTip("Tick or untick every frame of the stack at once. Partly filled: some frames are unticked.");
    hl->addWidget(allFrames_);
    hl->addStretch(1);
    // sorting and removing, where the list is: both were only in the right-click menu of a frame's row
    QToolButton* sortBtn = new QToolButton;
    sortBtn->setText("Sort");
    sortBtn->setAutoRaise(true);
    sortBtn->setPopupMode(QToolButton::InstantPopup);
    sortBtn->setToolTip("Put the list, and so the stack, in order: by file name, by the time the frames were taken, or reversed.");
    QMenu* sortMenu = new QMenu(sortBtn);
    sortMenu->addAction("By name", this, [this] { sortFrames(false); });
    sortMenu->addAction("By time taken", this, [this] { sortFrames(true); });
    sortMenu->addSeparator();
    sortMenu->addAction("Reverse the order", this, &MainWindow::reverseFrames);
    sortBtn->setMenu(sortMenu);
    hl->addWidget(sortBtn);
    QToolButton* removeBtn = new QToolButton;
    removeBtn->setText("Remove");
    removeBtn->setAutoRaise(true);
    removeBtn->setPopupMode(QToolButton::InstantPopup);
    removeBtn->setToolTip("Take rows out of the list. The files stay on disk; opening the folder again lists them all.");
    QMenu* removeMenu = new QMenu(removeBtn);
    removeMenu->addAction("The selected rows (Delete)", this, &MainWindow::removeSelectedFrames);
    removeMenu->addAction("The unticked frames", this, [this] {
        QList<QListWidgetItem*> rows;
        for (int r = 0; r < frameList_->count(); ++r) {
            QListWidgetItem* o = frameList_->item(r);
            if (o->data(Qt::UserRole).toInt() >= 0 && !o->data(kDustRowRole).toBool() && o->checkState() != Qt::Checked) rows << o;
        }
        removeFrameRows(rows);
    });
    removeMenu->addAction("The greyed files (not part of the stack)", this, [this] {
        QList<QListWidgetItem*> rows;
        for (int r = 0; r < frameList_->count(); ++r)
            if (frameList_->item(r)->data(Qt::UserRole).toInt() < 0) rows << frameList_->item(r);
        removeFrameRows(rows);
    });
    removeBtn->setMenu(removeMenu);
    hl->addWidget(removeBtn);
    fbl->addWidget(head);
    fbl->addWidget(frameList_, 1);
    connect(allFrames_, &QCheckBox::clicked, this, [this] {
        if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); syncAllFramesBox(); return; }
        // the box has already moved on from the state it showed; decide from the rows themselves
        int ticked = 0, total = 0;
        for (int r = 0; r < frameList_->count(); ++r) {
            QListWidgetItem* o = frameList_->item(r);
            if (o->data(Qt::UserRole).toInt() < 0 || o->data(kDustRowRole).toBool()) continue;
            ++total;
            if (o->checkState() == Qt::Checked) ++ticked;
        }
        const Qt::CheckState to = ticked == total && total > 0 ? Qt::Unchecked : Qt::Checked;
        for (int r = 0; r < frameList_->count(); ++r) {
            QListWidgetItem* o = frameList_->item(r);
            if (o->data(Qt::UserRole).toInt() >= 0 && !o->data(kDustRowRole).toBool()) o->setCheckState(to);
        }
        syncAllFramesBox();
        note(to == Qt::Checked ? "Every frame is in the next render." : "Every frame unticked; tick the ones to stack.", 4000);
    });
    connect(frameList_, &QListWidget::itemChanged, this, [this](QListWidgetItem*) { syncAllFramesBox(); });
    framesDock_->setWidget(framesBox);
    addDockWidget(Qt::LeftDockWidgetArea, framesDock_);
    connect(frameList_, &QListWidget::currentRowChanged, this, &MainWindow::showFrame);
    connect(frameList_, &QListWidget::customContextMenuRequested, this, &MainWindow::frameMenu);
    // Undo: every change to the list's rows is looked at once the event that made it is over (listChanged)
    listWatch_.setSingleShot(true);
    connect(&listWatch_, &QTimer::timeout, this, &MainWindow::listChanged);
    {
        auto poke = [this] { if (!listWatch_.isActive()) listWatch_.start(0); };
        QAbstractItemModel* m = frameList_->model();
        connect(m, &QAbstractItemModel::rowsInserted, this, poke);
        connect(m, &QAbstractItemModel::rowsRemoved, this, poke);
        connect(m, &QAbstractItemModel::rowsMoved, this, poke);
        connect(m, &QAbstractItemModel::layoutChanged, this, poke);
        connect(m, &QAbstractItemModel::dataChanged, this, poke);
    }

    // ---- right: parameters (in a scroll area: the panel is taller than small screens)
    QDockWidget* params = new QDockWidget("Render", this);
    params->setObjectName("render");
    params->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetClosable);
    QWidget* pw = new QWidget;
    QVBoxLayout* pl = new QVBoxLayout(pw);

    QGroupBox* og = new QGroupBox("Outputs");
    outputGrid_ = new QGridLayout(og);
    for (int i = 0; i < kNumOutputs; ++i) {
        QCheckBox* cb = new QCheckBox(kOutputs[i], og);
        cb->setToolTip(kOutputHelp[i]);
        cb->setChecked(i < kStdOutputs);
        outputs_[kOutputs[i]] = cb;
    }
    showOutputBoxes();
    pl->addWidget(og);

    QGroupBox* sg = new QGroupBox("Settings");
    QFormLayout* fl = new QFormLayout(sg);
    scale_ = new QComboBox;
    scale_->addItems({"Full resolution", "Half resolution (fast preview)"});
    fl->addRow("Output", scale_);
    ref_ = new QComboBox;
    ref_->addItems({"Middle frame", "First frame", "Last frame"});
    ref_->setToolTip("The frame whose pixel grid the output uses. Middle minimises the largest warp.");
    fl->addRow("Reference", ref_);
    lockScale_ = new QCheckBox("Lock scale (telecentric optics)");
    lockScale_->setToolTip("Apply no scale change between frames; use for telecentric objectives.");
    fl->addRow("", lockScale_);
    // the rolling shutter's two corrections (FINDINGS 51). Both are measured by every alignment and shown in the frame
    // list; these put the measurements into the warps. They live in File > Preferences > General; the warp correction
    // is on by default (it removes most doubled edges), banding off.
    fixRs_ = new QCheckBox("Correct rolling-shutter warp");
    fixRs_->setChecked(true);
    fixRs_->setToolTip("Checked: each frame's rows are shifted back by the rolling-shutter displacement the alignment measured\n"
                       "(the \"warp\" value in the frame list), which removes doubled edges. Saved files get \"_rs\" in the name.\n"
                       "Unchecked: no correction.");
    fixBanding_ = new QCheckBox("Correct LED banding");
    fixBanding_->setToolTip("Checked: each frame's rows are divided by the brightness ripple the LED's flicker left across them\n"
                            "(the \"band\" value in the frame list), so regions taken from different frames meet at the same brightness.\n"
                            "Saved files get \"_band\" in the name. Unchecked: no correction.");
    liveRes_ = new QComboBox;
    liveRes_->addItem("Off (fastest)", 0);
    liveRes_->addItem("Low (1/12)", 12);
    liveRes_->addItem("Medium (1/6)", 6);
    liveRes_->addItem("High (1/3)", 3);
    liveRes_->addItem("Full (what the view shows)", 1);
    liveRes_->setCurrentIndex(2);
    liveRes_->setToolTip("Resolution of the live view while rendering, as a fraction of the output. Full renders only the part of the\n"
                         "frame the view shows, at the screen's resolution: a quarter-resolution frame at Fit, a full-resolution crop at\n"
                         "1:1, about 2 Mpx either way, so it sweeps as smoothly as High. Every image copied off a GPU costs its uploads\n"
                         "about 3 ms, so views are limited to about 60 a second. Off shows only the finished outputs.");
    fl->addRow("Live view", liveRes_);
    // the warp's resampling filter
    interp_ = new QComboBox;
    interp_->addItems({"Bilinear", "Bicubic", "Lanczos 3", "Lanczos 8"});   // the order of stackcore::Interp
    interp_->setCurrentIndex(1);
    interp_->setToolTip("How every frame is resampled onto the output grid when it is aligned.\n"
                        "Bicubic (the default, OpenCV's a = -0.75) is the reference the engine was validated with. Lanczos 3 keeps about\n"
                        "1 % more fine detail for 0.3 s more per render; Lanczos 8 about 3 % more for 3.3 s more (about 150 frames).\n"
                        "Bilinear is softest and fastest (8 % less). Changing it changes every output.");
    // (not in the Render column: File > Preferences > General holds it; the setting is kept as before)
    // the soft-frame cutoff (FINDINGS 49)
    softCutoff_ = new QDoubleSpinBox;
    softCutoff_->setRange(0.50, 0.99);
    softCutoff_->setSingleStep(0.01);
    softCutoff_->setDecimals(2);
    softCutoff_->setValue(0.90);
    softCutoff_->setToolTip("A frame is flagged soft (amber) when its sharpness is under this share of its neighbours'.\n"
                            "Larger: more frames are flagged. Smaller: fewer. Default 0.90.\n"
                            "It applies to the last render or check at once; the list shows each frame's share as \"sharp 0.97\".");
    connect(softCutoff_, &QDoubleSpinBox::valueChanged, this, [this](double) {   // the list's flags again, from the job that set them
        if (check_ && (int)check_->align.T.size() == checkItems_.size()) labelWobble(check_->align, nullptr, &checkItems_);
        else if (result_ && (int)result_->align.T.size() == jobItems_.size()) labelWobble(result_->align, &result_->result);
        if (!graphRun_.file.isEmpty()) framegraph::saveRun(graphRun_);   // (the kept numbers with the new soft flags)
    });
    mainForm_ = fl;
    smoothing_ = new QDoubleSpinBox;
    smoothing_->setRange(0, 6);
    smoothing_->setSingleStep(0.5);
    smoothing_->setDecimals(1);
    smoothing_->setValue(2);
    smoothing_->setToolTip("How much of C's weak detail is taken from B instead of the sharpest frame.\n"
                           "Larger: cleaner, less fine detail. Smaller: more fine detail, more grain.\n"
                           "0 = none. Default 2; 3 equals Cn.");
    fl->addRow("Smoothing (C)", smoothing_);
    cradius_ = new QDoubleSpinBox;
    cradius_->setRange(0, 200);
    cradius_->setSingleStep(4);
    cradius_->setDecimals(0);
    cradius_->setSuffix(" px");
    cradius_->setValue(32);
    cradius_->setToolTip("How far the frame of a strong edge reaches in C, in sensor pixels.\n"
                         "Larger: fewer ghost outlines beside edges; a small feature near a stronger edge is lost.\n"
                         "Smaller: such features are kept; more ghost outlines. 0 = off. Default 32. It also changes B.");
    fl->addRow("Radius (C)", cradius_);
    bradius_ = new QDoubleSpinBox;
    bradius_->setRange(0, 200);
    bradius_->setSingleStep(4);
    bradius_->setDecimals(0);
    bradius_->setSuffix(" px");
    bradius_->setValue(0);
    bradius_->setToolTip("Blurs each frame's focus before B's depth map is made, in sensor pixels.\n"
                         "Larger: a strong edge takes more of what is beside it; small features near it lose their depth.\n"
                         "Smaller: the reverse. 0 = off (default).");
    fl->addRow("Radius (B)", bradius_);
    fov_ = new QDoubleSpinBox;
    fov_->setRange(0, 1000);
    fov_->setDecimals(2);
    fov_->setSingleStep(0.01);
    fov_->setSuffix(" mm");
    fov_->setSpecialValueText("unknown");
    fov_->setToolTip("Width of one whole frame on the specimen, in mm. It gives the scale bar, the measured lengths and the report's µm/px.\n"
                     "Kept for each folder: a folder opened for the first time starts at unknown.");
    {   // the field, and beside it the value last used while this folder's is unknown: one click sets it
        QWidget* row = new QWidget;
        QHBoxLayout* rl = new QHBoxLayout(row);
        rl->setContentsMargins(0, 0, 0, 0);
        rl->setSpacing(4);
        fovLast_ = new QToolButton;
        fovLast_->setToolTip("Use the field of view last set (in another folder) for this folder too.");
        fovLast_->hide();
        connect(fovLast_, &QToolButton::clicked, this, [this] { if (lastFov_ > 0) fov_->setValue(lastFov_); });
        rl->addWidget(fov_, 1);
        rl->addWidget(fovLast_);
        fl->addRow("Field of view", row);
    }
    // a value set by hand (or with the button) is this folder's from now on, and the one offered to the next folder
    connect(fov_, QOverload<double>::of(&QDoubleSpinBox::valueChanged), this, [this](double v) {
        if (!folder_.isEmpty()) {
            QSettings s = appSettings();
            if (v > 0) s.setValue("fovByFolder/" + fovKey(folder_), v);
            else s.remove("fovByFolder/" + fovKey(folder_));
        }
        if (v > 0) lastFov_ = v;
        updateFovLast();
    });
    outDir_ = new QLineEdit;
    outDir_->setPlaceholderText("<folder>_stacker");
    outDir_->setToolTip("Where the TIFFs and report.json are written after a render.\nWhen it holds another stack's files, this stack gets its own folder inside it.");
    {   // the field with a browse button: the folder can be typed or chosen
        QWidget* row = new QWidget;
        QHBoxLayout* rl = new QHBoxLayout(row);
        rl->setContentsMargins(0, 0, 0, 0);
        rl->setSpacing(4);
        QToolButton* browse = new QToolButton;
        browse->setText("Browse…");
        browse->setToolTip("Choose the folder the outputs and report.json are written to.\nIt applies to this stack; another folder opened starts at <folder>_stacker again.");
        connect(browse, &QToolButton::clicked, this, [this] {
            QString start = outDir_->text();
            while (!start.isEmpty() && !QDir(start).exists()) { const QString up = QFileInfo(start).absolutePath(); if (up == start) break; start = up; }
            const QString d = QFileDialog::getExistingDirectory(this, "Output folder", start.isEmpty() ? folder_ : start);
            if (!d.isEmpty()) outDir_->setText(QDir::toNativeSeparators(d));
        });
        rl->addWidget(outDir_, 1);
        rl->addWidget(browse);
        fl->addRow("Output folder", row);
    }
    {   // the dust map (File > Set dust map): its name, a button to choose one and one to drop it
        QWidget* row = new QWidget;
        QHBoxLayout* rl = new QHBoxLayout(row);
        rl->setContentsMargins(0, 0, 0, 0);
        rl->setSpacing(4);
        dustLabel_ = new QLabel("none");
        dustLabel_->setToolTip("A photograph of an evenly lit white background, taken through the same optics: the dust it shows is taken out of\n"
                               "every frame before stacking, so a speck on the sensor leaves no trail. It must have the frames' size.\n"
                               "How dark each speck is, is measured on the frames of every render (a white frame shows where, not how much).");
        QToolButton* choose = new QToolButton;
        choose->setText("Choose…");
        choose->setToolTip("Choose the dust map: a photograph of an evenly lit white background (File > Set dust map).");
        connect(choose, &QToolButton::clicked, this, [this] { chooseDustMap(); });
        dustClear_ = new QToolButton;
        dustClear_->setText("×");
        dustClear_->setToolTip("Stop using the dust map.");
        dustClear_->setEnabled(false);
        connect(dustClear_, &QToolButton::clicked, this, [this] { setDustMap({}, false); });
        rl->addWidget(dustLabel_, 1);
        dustAdjust_ = new QToolButton;
        dustAdjust_->setText("Spots…");
        dustAdjust_->setToolTip("See what is found in the dust map, and set how sensitive the search is.");
        dustAdjust_->setEnabled(false);
        connect(dustAdjust_, &QToolButton::clicked, this, [this] { if (!dustPath_.isEmpty() && !worker_.running()) setDustMap(dustPath_, false); });
        rl->addWidget(choose);
        rl->addWidget(dustAdjust_);
        rl->addWidget(dustClear_);
        fl->addRow("Dust map", row);
    }
    pl->addWidget(sg);

    // ---- advanced: the depth / composition parameters, at the validated defaults unless ticked
    advanced_ = new QGroupBox("Advanced (depth and composition)");
    advanced_->setCheckable(true);
    advanced_->setChecked(false);
    advanced_->setToolTip("Checked = B is rendered with the settings below.\n"
                          "Unchecked = with their defaults.");
    QFormLayout* al = new QFormLayout(advanced_);
    auto dspin = [](double lo, double hi, double step, double val, int dec, const QString& suffix, const QString& tip) {
        QDoubleSpinBox* s = new QDoubleSpinBox;
        s->setRange(lo, hi);
        s->setSingleStep(step);
        s->setDecimals(dec);
        s->setValue(val);
        s->setSuffix(suffix);
        s->setToolTip(tip);
        return s;
    };
    // Seven parameters are made but not shown, and stay at their defaults (loadSettings does not read them): with
    // thirteen in the panel no one of them could be tuned by eye, and sweeps over them did not help. The command
    // line still takes each of them.
    auto fixed = [this](QDoubleSpinBox* s) { s->setParent(advanced_); s->hide(); return s; };
    focusRadius_ = fixed(dspin(1, 30, 1, 6, 0, " px", "Focus measure window (pass 1), in sensor pixels. Default 6."));
    focusPower_ = fixed(dspin(1, 8, 0.5, 4, 1, "", "Exponent on the focus measure when the frames compete. Default 4."));
    depthRes_ = new QComboBox;
    depthRes_->addItem("1/4 of the sensor (default)", 0.25);
    depthRes_->addItem("1/2 of the sensor", 0.5);
    depthRes_->addItem("Full (small stacks only)", 1.0);
    depthRes_->setCurrentIndex(0);
    // (1/2 measures the focus at two scales, StackOptions::po.depth_two_scale: with one scale it lost broad faint
    // detail on every stack it was compared on. The finer of the two has each frame's noise taken off)
    depthRes_->setToolTip("Resolution of B's depth map.\n"
                          "1/4 (default): fastest.\n"
                          "1/2: cleaner gaps and edges around stacked crystals; fine texture can come out a little softer.\n"
                          "More time, and about 6 GB of GPU memory for 200 full frames.\n"
                          "Full: small stacks only (about 25 GB for 200 frames).");
    al->addRow("Depth resolution", depthRes_);
    depthFmPx_ = fixed(dspin(1, 30, 1, 6, 0, " px", "Window of the normalised Laplacian in the depth volume, in depth-volume pixels. Default 6;\n"
                                                     "3 at 1/2 resolution gave the tightest edges on the synthetic stack."));
    volAggPx_ = fixed(dspin(0, 128, 4, 0, 0, " px", "Edge-aware aggregation of the depth volume, in sensor pixels. Off: it widened the halo beside crystals."));
    refineR_ = new QSpinBox;
    refineR_->setRange(-1, 200);
    refineR_->setSpecialValueText("auto");
    refineR_->setValue(12);
    refineR_->setSuffix(" frames");
    refineR_->setToolTip("How many frames from the coarse depth the fine focus may look, either way.\n"
                         "Larger: a narrower blurred band beside crystals; may draw arcs around them or look through clear crystals.\n"
                         "Smaller: fewer arcs, a wider band. Default 12. 0 = no fine focus. auto = a fifth of the stack (12 to 60).");
    // ("Fine focus", as the sweep and the progress line call it: "Refine" is the compare window's tool for regions)
    al->addRow("Fine focus range", refineR_);
    refineFmPx_ = dspin(1, 40, 0.5, 9, 1, " px", "The area the fine focus judges sharpness over, in sensor pixels.\n"
                                                  "Larger: smoother, less noise; fine detail follows its surroundings.\n"
                                                  "Smaller: fine detail is followed closer; more noise. Default 9.");
    al->addRow("Fine focus window", refineFmPx_);
    softPx_ = dspin(0.5, 30, 0.5, 5, 1, " px", "Width of the blend where neighbouring pixels of B come from different frames, in sensor pixels.\n"
                                                "Larger: softer transitions. Smaller: crisper; the edge of a halo shows as a line. Default 5.");
    al->addRow("Edge fade", softPx_);
    glowGuard_ = new QCheckBox("Keep edge glow off the background");
    glowGuard_->setChecked(true);
    glowGuard_->setToolTip("B only.\n"
                           "Checked = featureless background on the dark side of a bright edge comes from a frame that edge's blur has not reached.\n"
                           "Unchecked = every pixel from its own sharpest frame; a pale band or glow can lie beside crystals. Default: checked.");
    al->addRow("", glowGuard_);
    haloPrior_ = fixed(dspin(0, 10, 0.5, 2, 1, "", "B's preference for darker frames beside bright objects (the spill zone). Default 2."));
    darkPrior_ = fixed(dspin(0, 10, 0.5, 1, 1, "", "B's preference for darker frames in featureless pixels (defocused background). Default 1."));
    darkReach_ = fixed(dspin(0, 200, 4, 24, 0, " px", "How far from sharp content the dark prior stays off, in sensor pixels. Default 24."));
    // (no longer in the panel: off. The band of background they gave to the nearest sharp detail took real detail
    // with it, and B's wide fade now deals with the seams they were for)
    flatBlur_ = fixed(dspin(0, 512, 16, 0, 0, " px", "Flat smoothing. Off."));
    endClaim_ = new QCheckBox("Surroundings from the nearest end frame", advanced_);
    endClaim_->hide();
    QPushButton* resetAdv = new QPushButton("Defaults");
    resetAdv->setToolTip("Put every advanced setting back to its default.");
    connect(resetAdv, &QPushButton::clicked, this, [this] {
        depthRes_->setCurrentIndex(0);
        refineR_->setValue(12); refineFmPx_->setValue(9); softPx_->setValue(5); glowGuard_->setChecked(true);
    });
    al->addRow("", resetAdv);
    pl->addWidget(advanced_);
    // a sweep from the panel itself (it is also Compare > Run sweep)
    QPushButton* sweepBtn = new QPushButton("Run sweep…");
    sweepBtn->setToolTip("Render B several times, each with one setting changed from this panel's,\nand compare the results side by side (Ctrl+Shift+R).");
    connect(sweepBtn, &QPushButton::clicked, this, &MainWindow::runSweep);
    pl->addWidget(sweepBtn);

    // ---- performance: what the benchmark tunes. Machine settings, not render settings: the group lives in
    // File > Preferences, built here because perfToUi / perfFromUi read its widgets
    perfGroup_ = new QGroupBox("Performance");
    QGroupBox* perf = perfGroup_;
    perf->setToolTip("Hardware settings. They change the speed, never the result: B and C are bit-identical across all of them.\n"
                     "Tools > Benchmark tries them and applies the fastest.");
    QFormLayout* pfl = new QFormLayout(perf);
    QWidget* gw = new QWidget;
    QVBoxLayout* gl = new QVBoxLayout(gw);
    gl->setContentsMargins(0, 0, 0, 0);
    gl->setSpacing(2);
    for (const GpuInfo& g : gpus_) {
        QCheckBox* cb = new QCheckBox(g.label());
        cb->setChecked(true);
        cb->setToolTip(QString("%1 streaming multiprocessors. Untick to leave this card out.").arg(g.sms));
        gpuBoxes_ << cb;
        gl->addWidget(cb);
    }
    if (gpus_.isEmpty()) gl->addWidget(new QLabel("no CUDA GPU found"));
    pfl->addRow("GPUs", gw);
    streams_ = new QSpinBox;
    streams_->setRange(1, 4);
    streams_->setValue(2);
    streams_->setToolTip("Upload / compute streams per GPU in the fusion passes. More overlaps transfers with kernels but costs GPU memory per slot.");
    pfl->addRow("Streams per GPU", streams_);
    readers_ = new QSpinBox;
    readers_->setRange(1, 64);
    readers_->setValue(PerfSettings().readers);   // 16, fewer on a PC with fewer cores
    readers_->setToolTip("TIFF reader threads. Matters when the frames come from disk; resident frames are uploaded without reading.");
    pfl->addRow("Reader threads", readers_);
    pairThreads_ = new QSpinBox;
    pairThreads_->setRange(1, 8);
    pairThreads_->setValue(3);
    pairThreads_->setToolTip("Alignment pairs solved at once per GPU (each on its own stream). The arithmetic per pair is unchanged.");
    pfl->addRow("Pairs in flight", pairThreads_);
    cacheFrames_ = new QCheckBox("Keep the frames resident in host memory");
    cacheFrames_->setChecked(true);
    cacheFrames_->setToolTip("Frames are read once, while the folder's thumbnails load, and kept pinned (within what is free, and at most 60 % of the machine's RAM) for\n"
                             "every pass and the next render of the same folder; a render starts at the alignment and the GPUs pull the frames at\n"
                             "PCIe speed instead of the disk's. A frame changed on disk is read again. Untick to read from disk every pass.");
    pfl->addRow("", cacheFrames_);
    QPushButton* benchBtn = new QPushButton("Benchmark…");
    connect(benchBtn, &QPushButton::clicked, this, &MainWindow::benchmark);
    pfl->addRow("", benchBtn);
    // (not added to the Render column: the Preferences dialog takes the group)

    pl->addStretch(1);
    QScrollArea* scroll = new QScrollArea;
    scroll->setWidget(pw);
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAsNeeded);   // a narrow dock scrolls instead of clipping the spin boxes
    params->setWidget(scroll);
    guardWheel(pw);           // the settings in the panel, and those that Preferences shows
    guardWheel(perfGroup_);
    for (QWidget* w : {(QWidget*)interp_, (QWidget*)softCutoff_}) { w->setFocusPolicy(Qt::StrongFocus); w->installEventFilter(new WheelGuard(w)); }
    params->setMinimumWidth(380);   // the form's fields collapsed to nothing when the window was made small
    addDockWidget(Qt::RightDockWidgetArea, params);

    // ---- bottom: geometry + log
    QDockWidget* geo = new QDockWidget("Geometry report", this);
    geo->setObjectName("geometry");
    geo->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetClosable);
    geometry_ = new QLabel("—");
    geometry_->setTextInteractionFlags(Qt::TextSelectableByMouse);
    geometry_->setMargin(6);
    geometry_->setAlignment(Qt::AlignLeft | Qt::AlignTop);
    geometry_->setWordWrap(true);
    {   // the short report, and a button for the figures behind it
        QWidget* box = new QWidget;
        QHBoxLayout* row = new QHBoxLayout(box);
        row->setContentsMargins(0, 0, 6, 0);
        row->addWidget(geometry_, 1);
        geoDetails_ = new QToolButton;
        geoDetails_->setText("Details");
        geoDetails_->setCheckable(true);
        geoDetails_->setEnabled(false);
        geoDetails_->setToolTip("Checked = the report with all its figures: the alignment, each flag's numbers, where the time went.\n"
                                "Unchecked = the short report. Tools > Copy geometry report copies all of it either way.");
        geoDetails_->setChecked(appSettings().value("ui/geometryDetails", false).toBool());
        connect(geoDetails_, &QToolButton::toggled, this, [this, geo](bool on) {
            appSettings().setValue("ui/geometryDetails", on);
            // the panel grows for the details by itself; back at the short report it gets the height it had
            if (on) geoShortHeight_ = geo->height();
            showGeometry();
            if (!on && geoShortHeight_ > 0 && geo->isVisible() && !geo->isFloating()) resizeDocks({geo}, {geoShortHeight_}, Qt::Vertical);
        });
        row->addWidget(geoDetails_, 0, Qt::AlignTop);
        geo->setWidget(box);
    }
    addDockWidget(Qt::BottomDockWidgetArea, geo);
    QDockWidget* lg = new QDockWidget("Log", this);
    lg->setObjectName("log");
    lg->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetClosable);
    log_ = new QPlainTextEdit;
    log_->setReadOnly(true);
    log_->setMaximumBlockCount(2000);
    lg->setWidget(log_);
    addDockWidget(Qt::BottomDockWidgetArea, lg);
    tabifyDockWidget(geo, lg);
    // the live hardware panel (the Preferences line is a start-up snapshot and cannot show a run)
    hwDock_ = new QDockWidget("Hardware", this);
    hwDock_->setObjectName("hardware");
    hwDock_->setFeatures(QDockWidget::DockWidgetMovable | QDockWidget::DockWidgetClosable);
    hw_ = new HwMonitor(gpus_);
    hw_->setPinnedProvider([this] { return worker_.cache()->bytes(); });
    hwDock_->setWidget(hw_);
    addDockWidget(Qt::BottomDockWidgetArea, hwDock_);
    tabifyDockWidget(lg, hwDock_);
    geo->raise();
    resizeDocks({geo, lg}, {110, 110}, Qt::Vertical);
    resizeDocks({framesDock_, params}, {200, 330}, Qt::Horizontal);

    // the panel toggles in the View menu
    for (QMenu* m : menuBar()->findChildren<QMenu*>())
        if (m->title() == "&View")
            for (QDockWidget* d : {framesDock_, params, geo, lg, hwDock_}) m->addAction(d->toggleViewAction());

    status_ = new QLabel("");
    statusBar()->addPermanentWidget(status_);
    tipsOnLabels(this);
    tipsOnLabels(perfGroup_);   // (it moves to File > Preferences)
}

// ----------------------------------------------------------------------------- settings

void MainWindow::loadSettings() {
    QSettings s = appSettings();
    restoreGeometry(s.value("ui/geometry").toByteArray());
    restoreState(s.value("ui/state").toByteArray());
    theme_ = s.value("ui/theme", "dark").toString();
    depthStyle_ = DepthStyle::load(s);
    depthBar_->setStyle(depthStyle_);
    setDeveloper(s.value("ui/developer", true).toBool());   // on at the first start (off until 1.0.7); a saved choice stays
    for (QMenu* m : menuBar()->findChildren<QMenu*>())
        if (m->title() == "&Theme")
            for (QAction* a : m->actions()) a->setChecked(a->data().toString() == theme_);
    recent_ = s.value("recent").toStringList();
    updateRecent();
    // a number outside a list (a settings file edited by hand, or from another version) takes the default: a blank
    // list rendered with whatever its empty value meant
    auto combo = [](QComboBox* c, int v, int def) { c->setCurrentIndex(v >= 0 && v < c->count() ? v : def); };
    s.beginGroup("render");
    for (const char* n : kOutputs) outputs_[n]->setChecked(s.value(QString("out_%1").arg(n), outputs_[n]->isChecked()).toBool());
    if (s.contains("extraOutputs")) {
        extraOutputs_ = s.value("extraOutputs").toString().split(',', Qt::SkipEmptyParts);
    } else {   // the first start with B, C and CBn as the standard outputs: what an older version had ticked is not kept
        extraOutputs_.clear();
        for (int i = 0; i < kNumOutputs; ++i) outputs_[kOutputs[i]]->setChecked(i < kStdOutputs);
        for (const char* n : kOutputs) s.setValue(QString("out_%1").arg(n), outputs_[n]->isChecked());
        s.setValue("extraOutputs", QString());
    }
    showOutputBoxes();
    combo(scale_, s.value("scale", 0).toInt(), 0);
    combo(ref_, s.value("ref", 0).toInt(), 0);
    lockScale_->setChecked(s.value("lockScale", false).toBool());
    fixRs_->setChecked(s.value("fixRs", true).toBool());
    fixBanding_->setChecked(s.value("fixBanding", false).toBool());
    combo(liveRes_, s.value("liveRes", 2).toInt(), 2);
    interp_->setCurrentIndex(std::clamp(s.value("interp", 1).toInt(), 0, interp_->count() - 1));   // an odd ini value: never a blank combo
    softCutoff_->setValue(s.value("softCutoff", 0.9).toDouble());
    smoothing_->setValue(s.value("smoothing", 2.0).toDouble());
    cradius_->setValue(s.value("cradius", 32.0).toDouble());
    bradius_->setValue(s.value("bradius", 0.0).toDouble());
    // the field of view is kept per folder (fovByFolder); this is the value last set, offered to a folder that has none
    lastFov_ = s.value("fov", 0.0).toDouble();
    existingMode_ = s.value("existing").toString() == "keep" ? "keep" : "replace";   // (up to 1.6.0 also "ask")
    updateFovLast();
    dustPath_ = s.value("dustMap").toString();   // read at the first render (a second or two), not at every start
    if (!dustPath_.isEmpty() && !QFileInfo::exists(dustPath_)) dustPath_.clear();
    dustDarker_ = std::clamp((float)s.value("dustDarker", 0.03).toDouble(), 0.01f, 0.10f);
    dustMargin_ = std::clamp(s.value("dustMargin", 9).toInt(), 2, 30);
    dustLabel_->setText(dustPath_.isEmpty() ? QString("none") : QFileInfo(dustPath_).fileName());
    dustClear_->setEnabled(!dustPath_.isEmpty());
    dustAdjust_->setEnabled(!dustPath_.isEmpty());
    s.endGroup();
    s.beginGroup("advanced");
    // 1.2.0: B is composed another way and the panel has four settings. What an older version stored was set for
    // the B of its time (and for nine settings that are gone from the panel) and is not read: the first start
    // after the update is at the defaults, with the group unticked
    const bool panel2 = s.value("panel", 0).toInt() >= 6;   // (2 to 5: test builds with other defaults)
    advanced_->setChecked(panel2 && s.value("enabled", false).toBool());
    combo(depthRes_, panel2 ? s.value("depthRes", 0).toInt() : 0, 0);
    refineR_->setValue(panel2 ? s.value("refineR", 12).toInt() : 12);
    refineFmPx_->setValue(panel2 ? s.value("refineFmPx", 9.0).toDouble() : 9.0);
    softPx_->setValue(panel2 ? s.value("fade", 5.0).toDouble() : 5.0);
    glowGuard_->setChecked(panel2 ? s.value("glowGuard", true).toBool() : true);
    s.endGroup();
    perfToUi(PerfSettings::load(s));
}

void MainWindow::saveSettings() {
    QSettings s = appSettings();
    s.setValue("ui/geometry", saveGeometry());
    s.setValue("ui/state", saveState());
    s.setValue("ui/theme", theme_);
    s.setValue("ui/developer", developer_);
    depthStyle_.save(s);
    s.setValue("recent", recent_);
    s.beginGroup("render");
    for (const char* n : kOutputs) s.setValue(QString("out_%1").arg(n), outputs_[n]->isChecked());
    s.setValue("extraOutputs", extraOutputs_.join(','));
    s.setValue("scale", scale_->currentIndex());
    s.setValue("ref", ref_->currentIndex());
    s.setValue("lockScale", lockScale_->isChecked());
    s.setValue("fixRs", fixRs_->isChecked());
    s.setValue("fixBanding", fixBanding_->isChecked());
    s.setValue("liveRes", liveRes_->currentIndex());
    s.setValue("interp", interp_->currentIndex());
    s.setValue("softCutoff", softCutoff_->value());
    s.setValue("smoothing", smoothing_->value());
    s.setValue("cradius", cradius_->value());
    s.setValue("bradius", bradius_->value());
    s.setValue("fov", lastFov_);
    s.setValue("existing", existingMode_);
    s.setValue("dustMap", dustPath_);
    s.setValue("dustDarker", (double)dustDarker_);
    s.setValue("dustMargin", dustMargin_);
    s.endGroup();
    s.beginGroup("advanced");
    s.setValue("panel", 6);
    s.setValue("enabled", advanced_->isChecked());
    s.setValue("depthRes", depthRes_->currentIndex());
    s.setValue("refineR", refineR_->value());
    s.setValue("refineFmPx", refineFmPx_->value());
    s.setValue("fade", softPx_->value());
    s.setValue("glowGuard", glowGuard_->isChecked());
    s.endGroup();
    perfFromUi().save(s);
}

void MainWindow::resetSettings() {
    if (QMessageBox::question(this, "xLamina", "Put every render, advanced and performance setting back to its default?") != QMessageBox::Yes) return;
    extraOutputs_.clear();
    for (int i = 0; i < kNumOutputs; ++i) outputs_[kOutputs[i]]->setChecked(i < kStdOutputs);
    showOutputBoxes();
    existingMode_ = "replace";
    if (existingBox_) existingBox_->setCurrentIndex(0);
    scale_->setCurrentIndex(0);
    ref_->setCurrentIndex(0);
    lockScale_->setChecked(false);
    fixRs_->setChecked(true);
    fixBanding_->setChecked(false);
    liveRes_->setCurrentIndex(2);
    interp_->setCurrentIndex(1);
    softCutoff_->setValue(0.9);
    smoothing_->setValue(2);
    cradius_->setValue(32);
    bradius_->setValue(0);
    advanced_->setChecked(false);
    depthRes_->setCurrentIndex(0);
    refineR_->setValue(12); refineFmPx_->setValue(9); softPx_->setValue(5); glowGuard_->setChecked(true);
    perfToUi(PerfSettings());
    note("Settings reset to the defaults.", 4000);
}

void MainWindow::updateRecent() {
    recentMenu_->clear();
    for (const QString& r : recent_) {
        QAction* a = recentMenu_->addAction(QDir::toNativeSeparators(r));
        connect(a, &QAction::triggered, this, [this, r] { openFolder(r); });
    }
    recentMenu_->setEnabled(!recent_.isEmpty());
    if (!recent_.isEmpty()) {
        recentMenu_->addSeparator();
        recentMenu_->addAction("Clear", this, [this] { recent_.clear(); updateRecent(); });
    }
}

// Developer controls: the Advanced depth / composition group, the C and B radii and the extra outputs are
// hidden by default (0.6.8). Hidden outputs are not rendered even when ticked; the values of hidden controls still
// apply (an Advanced group left ticked keeps its values), so toggling the menu changes nothing about a render.
void MainWindow::setDeveloper(bool on) {
    developer_ = on;
    if (devAct_ && devAct_->isChecked() != on) { devAct_->blockSignals(true); devAct_->setChecked(on); devAct_->blockSignals(false); }
    if (advanced_) advanced_->setVisible(on);
    if (mainForm_) { mainForm_->setRowVisible(cradius_, on); mainForm_->setRowVisible(bradius_, on); }
    showOutputBoxes();
    if (tabs_ && result_) {   // the depth tab comes and goes with the controls
        const bool onDepth = current_ == "depth";
        rebuildTabs();
        if (onDepth && !on) showOutput(tabs_->currentIndex());
    }
    if (twoUp_ && !on) twoUp_->setDepth(nullptr, depthStyle_);
}

bool MainWindow::outputOffered(int i) const {
    return i < kStdOutputs || (developer_ && extraOutputs_.contains(kOutputs[i]));
}

// An extra output ticked or unticked in Preferences. Ticked, it is offered and rendered from the next render on;
// its box in the Render panel can leave it out of a render without a way back through Preferences.
void MainWindow::setExtraOutput(const QString& name, bool on) {
    if (extraOutputs_.contains(name) == on) return;
    if (on) extraOutputs_ << name;
    else extraOutputs_.removeAll(name);
    outputs_[name]->setChecked(on);
    showOutputBoxes();
}

// The Render panel's boxes, the composite's methods and Preferences' ticks, after the outputs on offer changed. The
// boxes on offer are laid out again, four in a row, so that none stands behind a gap.
void MainWindow::showOutputBoxes() {
    if (!outputGrid_) return;
    int pos = 0;
    QStringList offered;
    for (int i = 0; i < kNumOutputs; ++i) {
        QCheckBox* cb = outputs_[kOutputs[i]];
        outputGrid_->removeWidget(cb);
        const bool on = outputOffered(i);
        if (on) { outputGrid_->addWidget(cb, pos / 4, pos % 4); ++pos; offered << kOutputs[i]; }
        cb->setVisible(on);
    }
    if (twoUp_) twoUp_->setOfferedMethods(offered);
    if (extraBox_) {
        extraBox_->setEnabled(developer_);
        for (QCheckBox* b : extraBox_->findChildren<QCheckBox*>()) {
            QSignalBlocker block(b);
            b->setChecked(extraOutputs_.contains(b->text()));
        }
    }
}

bool MainWindow::hasDepth() const {
    return result_ && result_->rc == 0 && result_->result.w > 0 &&
           result_->result.depth.size() == (size_t)result_->result.w * result_->result.h;
}

// the colours changed, here or in the two-up viewer: the tab's image is redrawn and the other window follows
void MainWindow::setDepthStyle(const DepthStyle& st, bool fromTwoUp) {
    DepthStyle s = st;
    s.overlay = 0;   // the overlay is the viewer's own
    const bool samePicture = s.sameImage(depthStyle_);
    depthStyle_ = s;
    depthBar_->setStyle(depthStyle_);
    if (!samePicture) {
        cache_.remove("depth");
        if (current_ == "depth") showOutput(tabs_->currentIndex());
    }
    if (!depthStyle_.highlight && hoverFrame_ >= 0) hoverFrame_ = -1;   // (a held layer stays: it was asked for by a click)
    if (!depthStyle_.popup) view_->setCursorNote({});
    updateDepthHighlight();   // the marking colour goes with the palette
    if (twoUp_ && !fromTwoUp) twoUp_->setDepthStyle(depthStyle_);
}

// the frame the depth map chose under the cursor: in the status bar for every output of the render, and in a
// popup beside the cursor on the depth tab
void MainWindow::depthHover(int x, int y) {
    const bool live = developer_ && hasDepth() && !worker_.running() && !current_.isEmpty() && current_ != "frame" && !compare_.contains(current_) &&
                      view_->image().size() == QSize(result_->result.w, result_->result.h) &&
                      x >= 0 && y >= 0 && x < result_->result.w && y < result_->result.h;
    if (!live) {
        view_->setCursorNote({});
        if (hoverFrame_ >= 0) { hoverFrame_ = -1; if (lockedFrame_ < 0) updateDepthHighlight(); }
        return;
    }
    const auto& R = result_->result;
    const int radius = depthStyle_.radiusAt(view_->zoom());   // the Within setting, or about 8 screen pixels
    const QString text = depthFrameText(R.depth.data(), R.w, R.h, result_->align.paths, x, y, radius);
    // (not over a message that was just put there to be read: the readout came back with every move of the mouse)
    if (!noteHeld()) statusBar()->showMessage(QString("%1 — x %2, y %3: %4").arg(current_).arg(x).arg(y).arg(QString(text).replace('\n', "; ")));
    const bool onDepth = current_ == "depth";
    view_->setCursorNote(onDepth && depthStyle_.popup ? text : QString());   // drawn by the view beside the cursor
    const int K = (int)result_->align.paths.size();
    const int k = onDepth && depthStyle_.highlight ? std::clamp((int)std::lround(R.depth[(size_t)y * R.w + x]), 0, K - 1) : -1;
    if (k != hoverFrame_) { hoverFrame_ = k; if (lockedFrame_ < 0) updateDepthHighlight(); }   // (a held layer stays marked)
}

// The frame under the cursor across the image: its pixels marked, the rest dimmed. Drawn for what the view shows
// only, at the screen's resolution (one overlay pixel per block of image pixels when zoomed out; a block is marked
// when any of its pixels is the frame's), so it costs the same at every zoom and follows pans and zooms.
bool MainWindow::depthLayers() const {
    return developer_ && hasDepth() && !worker_.running() && current_ == "depth" && !compare_.contains(current_) &&
           view_->image().size() == QSize(result_->result.w, result_->result.h);
}

// A layer held on show (or let go, k < 0): the view's label names it, so that what is marked is never in doubt.
void MainWindow::lockDepthFrame(int k) {
    if (k >= 0 && !depthLayers()) return;
    lockedFrame_ = k;
    updateDepthHighlight();
    if (current_ != "depth") return;
    if (k < 0) {
        view_->setLabel("depth");
        note("Layer let go: the frame under the cursor is marked again.", 5000);
        return;
    }
    const int K = (int)result_->align.paths.size();
    const QString name = QString::fromStdWString(result_->align.paths[k].filename().wstring());
    size_t px = 0;
    for (uint16_t v : depthIdx_) px += v == (uint16_t)k;
    view_->setLabel(QString("depth  ·  frame %1 of %2  ·  %3").arg(k + 1).arg(K).arg(name));
    statusBar()->showMessage(QString("Layer held: frame %1 of %2 (%3), %4 % of the image. Arrow keys or PgUp / PgDn step through the layers; Esc or a click on it lets go.")
                                 .arg(k + 1).arg(K).arg(name).arg(depthIdx_.empty() ? 0.0 : 100.0 * px / depthIdx_.size(), 0, 'f', 2));
}

// The next layer the depth map uses, in the stack's order; from the frame under the cursor (or the first) when none is held.
void MainWindow::stepDepthFrame(int delta) {
    if (!depthLayers() || delta == 0) return;
    const int K = (int)result_->align.paths.size();
    if (lockedFrame_ < 0 && hoverFrame_ < 0) updateDepthHighlight();   // (builds the list of frames in use)
    int k = shownFrame();
    if (k < 0) k = delta > 0 ? -1 : K;   // nothing marked: start at the stack's first (or last) layer
    if (depthHas_.size() != (size_t)K) {   // not built yet: every frame counts
        lockDepthFrame(std::clamp(k + (delta > 0 ? 1 : -1), 0, K - 1));
        return;
    }
    int n = k;
    for (int i = k + (delta > 0 ? 1 : -1); i >= 0 && i < K; i += delta > 0 ? 1 : -1) if (depthHas_[i]) { n = i; break; }
    if (n < 0 || n >= K) return;
    if (n == k && lockedFrame_ >= 0) { note(delta > 0 ? "This is the last layer the depth map uses." : "This is the first layer the depth map uses.", 4000); return; }
    lockDepthFrame(n);
}

void MainWindow::updateDepthHighlight() {
    if (hasDepth() && current_ == "depth") {
        const auto& R0 = result_->result;
        const int K0 = (int)result_->align.paths.size();
        if (depthIdx_.size() != R0.depth.size()) {   // the frame per pixel, rounded once per render; and which frames are used
            depthIdx_.resize(R0.depth.size());
            depthHas_.assign(K0, 0);
            for (size_t i = 0; i < R0.depth.size(); ++i) { depthIdx_[i] = (uint16_t)std::clamp((int)std::lround(R0.depth[i]), 0, K0 - 1); depthHas_[depthIdx_[i]] = 1; }
        }
    }
    if (shownFrame() < 0 || current_ != "depth" || (!depthStyle_.highlight && lockedFrame_ < 0) || !hasDepth()) {
        if (highlightOn_) { view_->setOverlay(QImage()); highlightOn_ = false; }
        return;
    }
    const auto& R = result_->result;
    const QRect vis = view_->visibleSceneRect().toAlignedRect().intersected(QRect(0, 0, R.w, R.h));
    if (vis.isEmpty()) return;
    const int s = std::max(1, (int)std::floor(1.0 / std::max(view_->zoom(), 1e-3)));
    view_->setOverlayAt(depthLayerMark(depthIdx_.data(), R.w, shownFrame(), vis, s, depthStyle_.palette), vis.topLeft(), s);
    highlightOn_ = true;
}

// developer aid (--hover FX,FY): the last tab (the depth map, with the developer controls) and a mouse move at that
// fraction of the view, as if the cursor were there, so an unattended run can be grabbed with the note and the
// highlight on show
void MainWindow::probeHover(double fx, double fy) {
    if (tabs_->count() == 0) return;
    tabs_->setCurrentIndex(tabs_->count() - 1);
    QWidget* vp = view_->viewport();
    const QPointF pos(fx * vp->width(), fy * vp->height());
    QMouseEvent e(QEvent::MouseMove, pos, vp->mapToGlobal(pos), Qt::NoButton, Qt::NoButton, Qt::NoModifier);
    QCoreApplication::sendEvent(vp, &e);
}

std::vector<std::string> MainWindow::selectedOutputs() const {
    std::vector<std::string> out;
    for (int i = 0; i < kNumOutputs; ++i)
        if (outputs_[kOutputs[i]]->isChecked() && outputOffered(i)) out.push_back(kOutputs[i]);
    return out;
}

void MainWindow::setTheme(const QString& theme) {
    theme_ = theme;
    applyTheme(theme);
    if (checkBtn_) checkBtn_->setStyleSheet(checkButtonStyle());
    appSettings().setValue("ui/theme", theme);
    if (theme == "system") note("The system style applies fully after a restart.", 6000);
}

PerfSettings MainWindow::perfFromUi() const {
    PerfSettings p;
    bool all = true;
    for (int i = 0; i < gpuBoxes_.size(); ++i) {
        if (gpuBoxes_[i]->isChecked()) p.gpus << gpus_[i].index;
        else all = false;
    }
    if (all || p.gpus.isEmpty()) p.gpus.clear();   // all cards (none ticked also means all)
    p.streams = streams_->value();
    p.readers = readers_->value();
    p.pairThreads = pairThreads_->value();
    p.cacheFrames = cacheFrames_->isChecked();
    return p;
}

void MainWindow::perfToUi(const PerfSettings& p) {
    // a list that names none of this PC's cards (a card was taken out) means all of them, as it does for a render
    bool any = false;
    for (const GpuInfo& g : gpus_) any = any || p.gpus.contains(g.index);
    for (int i = 0; i < gpuBoxes_.size(); ++i) gpuBoxes_[i]->setChecked(!any || p.gpus.contains(gpus_[i].index));
    streams_->setValue(p.streams);
    readers_->setValue(p.readers);
    pairThreads_->setValue(p.pairThreads);
    cacheFrames_->setChecked(p.cacheFrames);
}

// ----------------------------------------------------------------------------- folders and frames

// Raw files are left out of the file windows unless the second file type is chosen there (beside developed frames
// they only get in the way of picking); what can be done with one is said when it is chosen.
static const char* kRawPatterns = "*.cr3 *.cr2 *.crw *.nef *.nrw *.arw *.dng *.raf *.orf *.rw2 *.pef *.srw";
static bool isRawFile(const QString& path) {
    static const QStringList ext = QString(kRawPatterns).remove("*.").split(' ');
    return ext.contains(QFileInfo(path).suffix().toLower());
}
// A stack of chosen files: those of the first file's folder (a stack lives in one folder; files from elsewhere are
// named and left out). One file alone is not a stack: its folder opens instead.
void MainWindow::openFiles(const QStringList& paths) {
    if (paths.isEmpty()) return;
    const QString dir = QFileInfo(paths.first()).absolutePath();
    QStringList names, elsewhere;
    for (const QString& p : paths) {
        QFileInfo fi(p);
        if (fi.absolutePath().compare(dir, Qt::CaseInsensitive) == 0) names << fi.fileName();
        else elsewhere << fi.fileName();
    }
    if (names.size() < 2) { openFolder(dir); return; }
    openFolder(dir, names);
    if (!elsewhere.isEmpty())
        QMessageBox::information(this, "xLamina", QString("%1 file%2 from another folder left out (%3%4): a stack is the files of one folder.")
                                                      .arg(elsewhere.size()).arg(elsewhere.size() == 1 ? " was" : "s were", elsewhere.mid(0, 3).join(", "), elsewhere.size() > 3 ? ", …" : ""));
}

// Open…: a window that lists the photos (a folder picker lists folders only, so a folder full of photos looked
// empty and none could be chosen). One photo selected opens its whole folder; several are the stack.
void MainWindow::chooseFolder() {
    const QStringList all = QFileDialog::getOpenFileNames(this, "Open a stack: select one photo to open its whole folder, or several to stack only those",
                                                          folder_.isEmpty() ? recent_.value(0) : folder_,
                                                          QString("Frames (*.tif *.tiff *.jpg *.jpeg);;Frames and raw files (*.tif *.tiff *.jpg *.jpeg %1);;All files (*)").arg(kRawPatterns));
    if (all.isEmpty()) return;
    QStringList fns;
    for (const QString& f : all) if (!isRawFile(f)) fns << f;
    if (fns.isEmpty()) {
        QMessageBox::information(this, "xLamina", "These are raw files. xLamina stacks TIFF or JPEG frames: develop the raw files first (16-bit TIFF keeps the most), then open those.");
        return;
    }
    openFiles(fns);
}

// The dust map in use, when it is a file of the open folder, is listed like a frame but is not one: its row is grey
// and unticked, cannot be ticked, and no job takes it. (It stayed a ticked frame until the folder was opened again.)
// Dropping the map, or choosing another, makes the row a frame again.
void MainWindow::syncDustRow() {
    const QString dust = dustPath_.isEmpty() ? QString() : QFileInfo(dustPath_).absoluteFilePath();
    for (int r = 0; r < frameList_->count(); ++r) {
        QListWidgetItem* it = frameList_->item(r);
        const int idx = it->data(Qt::UserRole).toInt();
        if (idx < 0 || idx >= frames_.size()) continue;
        const bool is = !dust.isEmpty() && QFileInfo(frames_[idx]).absoluteFilePath().compare(dust, Qt::CaseInsensitive) == 0;
        if (is == it->data(kDustRowRole).toBool()) continue;
        it->setData(kDustRowRole, is);
        it->setCheckState(is ? Qt::Unchecked : Qt::Checked);
        it->setFlags(is ? it->flags() & ~Qt::ItemIsUserCheckable : it->flags() | Qt::ItemIsUserCheckable);
        it->setForeground(is ? QBrush(Qt::gray) : QBrush());
        it->setToolTip(is ? "The dust map in use: a photograph of a white background, not a frame. It is left out of the stack."
                          : "Untick to leave this frame out of the render. Wobble numbers appear here after a render.");
    }
    syncAllFramesBox();
    listNow_ = listState();   // not a change of the user's: nothing for Undo
}

// The engine writes each output under its own name (B.tif, C.tif) into the output folder. Files made from the same
// photos are replaced, as settings are tried; those of another stack are not (a day's folder holds many stacks, with
// one output folder): that render goes into a folder of its own inside, and the next render of its photos finds it.
QString MainWindow::placeOutputs(stackcore::JobOptions& jo, const QString& base, bool sweep) {
    const stackcore::OutputPlace p = stackcore::output_place(std::filesystem::path(base.toStdWString()), jo.align.paths, sweep);
    const QString dir = QString::fromStdWString(p.dir.wstring());
    jo.out = dir.toStdString();
    jo.place = true;
    jo.before = p.before;
    jo.stack.keep_existing = existingMode_ == "keep";
    const QString name = QFileInfo(dir).fileName();
    DiagLog::write(QString("output folder: %1").arg(p.same ? "holds this stack's files" : p.aside ? "holds another stack's files, a new folder inside" : "no files yet"));
    if (!p.aside) return {};
    return p.same ? QString("This stack's outputs are in the folder %1.").arg(name)
                  : QString("The output folder holds another stack's files: this one goes into the folder %1 inside it.").arg(name);
}

// ----------------------------------------------------------------------------- the field of view, per folder

// the folder's key in the settings: a hash of its path, so the settings file (which Help > Report a problem sends)
// names no folder
QString MainWindow::fovKey(const QString& folder) {
    const QString p = QDir::cleanPath(QFileInfo(folder).absoluteFilePath()).toLower();
    return QString::fromLatin1(QCryptographicHash::hash(p.toUtf8(), QCryptographicHash::Sha1).toHex().left(20));
}

// The folder that was just opened: its own field of view, or unknown. In a batch a folder without one of its own
// takes the panel's value as it stands (the batch renders with the panel's settings).
void MainWindow::loadFolderFov() {
    const double v = appSettings().value("fovByFolder/" + fovKey(folder_), 0.0).toDouble();
    if (v <= 0 && batchRunning_) return;
    {
        QSignalBlocker b(fov_);   // (not a value set by hand: nothing to store)
        fov_->setValue(v);
    }
    applyViewScale();
    updateFovLast();
}

void MainWindow::updateFovLast() {
    if (!fovLast_) return;
    const bool offer = fov_->value() <= 0 && lastFov_ > 0;
    if (offer) fovLast_->setText(QString("Last: %1 mm").arg(fov_->textFromValue(lastFov_)));
    fovLast_->setVisible(offer);
}

// ----------------------------------------------------------------------------- opening a stack

// The measured lines are kept as fractions of the image on show. An output is a crop of the frame, so the same
// fractions are another place and another length there: when the pane goes from one to the other the lines are moved
// to the same places of the specimen. An empty rectangle = not known (a comparison image of another size): no move.
void MainWindow::setMeasureSpace(const QRectF& s) {
    if (s.isEmpty() || s == measureSpace_) return;
    if (!measureSpace_.isEmpty() && view_->measureCount() > 0) {
        const QRectF a = measureSpace_;
        auto move = [&](QPointF p) { return QPointF((a.x() + p.x() * a.width() - s.x()) / s.width(), (a.y() + p.y() * a.height() - s.y()) / s.height()); };
        std::vector<QLineF> lines;
        for (const QLineF& l : view_->measures()) lines.push_back(QLineF(move(l.p1()), move(l.p2())));
        view_->setMeasures(lines);
    }
    measureSpace_ = s;
}

// Another stack takes the place of this one: the render (when it is in no file), retouching under way and the
// list's ticks and order go with it. Asked only when one of those would be lost.
bool MainWindow::confirmLeaveStack() {
    if (batchRunning_ || folder_.isEmpty()) return true;
    QStringList lost;
    if (result_ && result_->rc == 0 && !result_->result.names.empty() && !QFileInfo::exists(QDir(result_->outDir).filePath(QString::fromStdString(result_->result.names.front()) + ".tif")))
        lost << "the render on screen, which is in no file (Save as keeps it)";
    if (twoUp_ && twoUp_->hasUnsavedRetouch()) lost << "the retouching in the compare window, which is not saved";
    int unticked = 0, moved = 0, last = -1;
    for (int r = 0; r < frameList_->count(); ++r) {
        QListWidgetItem* it = frameList_->item(r);
        const int idx = it->data(Qt::UserRole).toInt();
        if (idx < 0 || it->data(kDustRowRole).toBool()) continue;
        if (it->checkState() != Qt::Checked) ++unticked;
        if (idx <= last) ++moved;   // out of the folder's order, or listed a second time
        last = std::max(last, idx);
    }
    if (unticked || moved) lost << QString("the list as you set it up (%1)").arg(unticked && moved ? QString("%1 frames unticked, the order changed").arg(unticked)
                                                                               : unticked ? QString("%1 frame%2 unticked").arg(unticked).arg(unticked == 1 ? "" : "s")
                                                                                          : QString("the order changed"));
    if (lost.isEmpty()) return true;
    QMessageBox box(QMessageBox::Question, "xLamina", "Opening another stack closes this one. What is lost:\n\n  • " + lost.join("\n  • "), QMessageBox::Cancel, this);
    QPushButton* go = box.addButton("Open the other stack", QMessageBox::AcceptRole);
    box.setDefaultButton(QMessageBox::Cancel);
    box.exec();
    return box.clickedButton() == go;
}

void MainWindow::openFolder(const QString& dir, const QStringList& only) {
    if (worker_.running()) {   // the running job refers to the list's rows (jobItems_, liveItem_, markedItem_)
        note(busyWhat() + "; open the folder when it has finished.", 4000);
        return;
    }
    QDir d(dir);
    QStringList files = frameFilesIn(dir);   // TIFF, JPEG (raw too in a build with LibRaw)
    if (!only.isEmpty()) {   // chosen files: the stack is these, the rest of the folder is not listed
        QStringList kept;
        for (const QString& f : files) if (only.contains(f, Qt::CaseInsensitive)) kept << f;
        files = kept;
    }
    if (files.size() < 2) {
        if (batchRunning_) { batchSkip(QString("%1 image files, a stack needs at least 2").arg(files.size())); return; }
        QMessageBox::warning(this, "xLamina", QString("%1\n\nholds %2 image files (TIFF or JPEG); a stack needs at least 2.").arg(dir).arg(files.size()));
        return;
    }
    // A folder of hundreds of images is someone's whole picture folder more often than one stack: every file would be
    // read for its size and its thumbnail (minutes for thousands), and one render takes at most kMaxFrames frames anyway.
    // Asked before anything is read; in a batch the folder is skipped.
    if (only.isEmpty() && files.size() > 500) {
        if (batchRunning_) { batchSkip(QString("%1 image files: more than one stack (at most %2 frames)").arg(files.size()).arg(stackcore::kMaxFrames)); return; }
        QMessageBox box(QMessageBox::Question, "xLamina",
                        QString("%1\n\nholds %2 image files. Opening them all reads every one of them, which takes a while, and one render "
                                "takes at most %3 frames.\n\nIf the stack is only some of these files, choose them.")
                            .arg(QDir::toNativeSeparators(dir)).arg(files.size()).arg(stackcore::kMaxFrames), QMessageBox::Cancel, this);
        QPushButton* pick = box.addButton("Choose files…", QMessageBox::AcceptRole);
        QPushButton* all = box.addButton(QString("Open all %1").arg(files.size()), QMessageBox::ActionRole);
        box.setDefaultButton(pick);
        DiagLog::write(QString("a folder of %1 image files: asked whether to open them all").arg(files.size()));
        box.exec();
        DiagLog::write(box.clickedButton() == pick ? "answer: choose files" : box.clickedButton() == all ? "answer: open all" : "answer: cancel");
        if (box.clickedButton() == pick) {
            const QStringList fns = QFileDialog::getOpenFileNames(this, "The frames of the stack (select several)", dir, "Frames (*.tif *.tiff *.jpg *.jpeg);;All files (*)");
            if (fns.size() > 1) openFiles(fns);
            else if (fns.size() == 1) note("A stack needs at least 2 files: select several (Shift or Ctrl + click).", 8000);
            return;
        }
        if (box.clickedButton() != all) return;
    }
    // The new folder is looked at before anything of the open one is let go: a folder that holds no stack, or a "no"
    // to the question below, leaves the list, the render and the measured lines as they were.
    // the stack is the files of the most common size; other files in the folder are listed greyed out. Between
    // two sizes with as many files each (raw files beside their exports) the developed files win: see run_align
    QMap<QPair<unsigned, unsigned>, int> sizes;
    QList<TiffInfo> infos;
    QApplication::setOverrideCursor(Qt::WaitCursor);
    for (const QString& f : files) {
        infos << tiff_probe(d.filePath(f).toStdWString());
        if (infos.last().ok()) sizes[{infos.last().width, infos.last().height}] += infos.last().raw ? 2 : 3;
    }
    QApplication::restoreOverrideCursor();
    QPair<unsigned, unsigned> best{0, 0};
    int bestn = 0;
    for (auto it = sizes.begin(); it != sizes.end(); ++it) if (it.value() > bestn) { best = it.key(); bestn = it.value(); }
    // the dust map is a photograph of a white background, not a frame: a file named as one (the one in use is
    // listed as a frame of the folder and kept out of the stack: syncDustRow)
    auto dustByName = [](const QString& file) {
        const QString lower = file.toLower();
        return lower.contains("dust map") || lower.contains("dustmap") || lower.contains("dust_map") || lower.contains("dust-map");
    };
    int usable = 0;
    for (int i = 0; i < files.size(); ++i) usable += !dustByName(files[i]) && infos[i].ok() && infos[i].width == best.first && infos[i].height == best.second;
    // nothing usable: say why (the reason was only in each grey row's tooltip, under "0 frames of 0 x 0. Press Render.")
    if (usable < 2) {
        QMap<QString, int> why;
        QString example;
        for (int i = 0; i < files.size(); ++i)
            if (!infos[i].ok()) { ++why[QString::fromStdString(infos[i].error)]; if (example.isEmpty()) example = files[i]; }
        QString top;
        int topn = 0;
        for (auto it = why.begin(); it != why.end(); ++it) if (it.value() > topn) { top = it.key(); topn = it.value(); }
        const QString msg = topn ? QString("None of the %1 image files in this folder can be stacked.\n\n%2 of them: %3 (for example %4).\n\n"
                                           "xLamina reads 8- or 16-bit RGB or grey TIFF (uncompressed, LZW or ZIP) and JPEG.")
                                       .arg(files.size()).arg(topn).arg(top, example)
                                 : QString("This folder holds no two images of the same size to stack.");
        if (batchRunning_) batchSkip(topn ? top : QString("no two images of one size"));
        else QMessageBox::warning(this, "xLamina", QDir::toNativeSeparators(dir) + "\n\n" + msg + (folder_.isEmpty() ? "" : "\n\nThe stack that was open stays open."));
        return;
    }
    if (!confirmLeaveStack()) return;
    // the compare window holds the render that is about to go: it closes (its own question about unsaved retouching
    // was part of the one just answered)
    if (twoUp_ && twoUp_->isVisible()) twoUp_->closeForNewStack();
    view_->clearMeasures();   // lines drawn on another stack's image
    measureSpace_ = QRectF();
    outFovFrac_ = 0;
    thumbs_.stop();
    thumbsDone_.clear();
    folder_ = dir;
    loadFolderFov();
    frames_.clear();
    frameTimes_.clear();
    jobItems_.clear();
    checkItems_.clear();
    checkRun_.clear();
    check_.reset();
    worker_.forgetAlignment();
    shifted_.clear();
    soft_.clear();
    warped_.clear();
    dropShifted_->setEnabled(false);
    dropSoft_->setEnabled(false);
    dropWarped_->setEnabled(false);
    clearGraph();
    resetListHistory();   // its states and the parked rows refer to the rows about to go
    frameList_->clear();
    liveItem_ = markedItem_ = nullptr;   // the rows they pointed at are gone
    liveView_->hide();
    // the last render belongs to the folder that was open: its tabs, its depth map and its Save as go with it (they
    // stayed, under the new folder's name, and Save as proposed the new folder for the old image)
    result_.reset();
    cache_.clear();
    depthIdx_.clear();
    depthHas_.clear();
    hoverFrame_ = -1;
    lockedFrame_ = -1;
    if (twoUp_) twoUp_->setDepth(nullptr, depthStyle_);
    rebuildTabs();
    if (tabs_->count() == 0) { current_.clear(); depthBar_->hide(); view_->setCursorNote({}); view_->setPrecise(false); view_->setOverlay(QImage()); view_->setImage(QImage(), false); view_->setLabel({}); }
    setBusy(false);
    colorSpace_ = QColorSpace();
    worker_.player()->setColorSpace(colorSpace_);
    int skipped = 0;
    QPixmap blankPx(frameList_->iconSize());
    blankPx.fill(QColor(40, 40, 40));
    QIcon blank(blankPx);
    for (int i = 0; i < files.size(); ++i) {
        const bool isDust = dustByName(files[i]);
        bool ok = !isDust && infos[i].ok() && infos[i].width == best.first && infos[i].height == best.second;
        QListWidgetItem* it = new QListWidgetItem(files[i]);
        it->setSizeHint(QSize(0, frameList_->iconSize().height() + 6));   // the same for every row (uniform sizes)
        if (ok) {
            frames_ << d.filePath(files[i]);
            frameTimes_ << QString::fromStdString(infos[i].datetime);
            it->setIcon(blank);   // holds the row height until the thumbnail arrives
            it->setFlags(it->flags() | Qt::ItemIsUserCheckable);
            it->setCheckState(Qt::Checked);
            it->setToolTip("Untick to leave this frame out of the render. Wobble numbers appear here after a render.");
            if (!colorSpace_.isValid() && !infos[i].icc.empty())
                colorSpace_ = QColorSpace::fromIccProfile(QByteArray((const char*)infos[i].icc.data(), (int)infos[i].icc.size()));
                worker_.player()->setColorSpace(colorSpace_);   // the live view converts to sRGB off the GUI thread
        } else {
            it->setForeground(Qt::gray);
            it->setFlags(it->flags() & ~Qt::ItemIsSelectable);
            it->setToolTip(isDust ? QString("A dust map, not a frame: left out of the stack. File > Set dust map uses it.")
                           : infos[i].ok() ? QString("%1 x %2: not the stack's size, left out").arg(infos[i].width).arg(infos[i].height)
                                         : QString::fromStdString(infos[i].error));
            ++skipped;
        }
        it->setData(Qt::UserRole, ok ? (int)frames_.size() - 1 : -1);
        frameList_->addItem(it);
    }
    outDir_->setText(QDir::toNativeSeparators(dir + "_stacker"));
    setWindowTitle(QString("xLamina %1 — %2").arg(XLAMINA_VERSION, QDir::toNativeSeparators(dir)));
    framesDock_->setWindowTitle(QString("Frames (%1)").arg(frames_.size()));
    syncDustRow();   // the dust map in use, when it is one of these files: listed, never stacked
    syncAllFramesBox();
    listNow_ = listState();   // Undo starts from the folder as opened
    QString note =QString("%1 frames of %2 x %3").arg(frames_.size()).arg(best.first).arg(best.second);
    if (!only.isEmpty()) note += " (the files you chose; the rest of the folder is left out)";
    if (skipped) note += QString(" (%1 other file%2 left out: point at a grey row for the reason)").arg(skipped).arg(skipped > 1 ? "s" : "");
    if (colorSpace_.isValid()) note += QString(", %1").arg(colorSpace_.description().isEmpty() ? "ICC profile" : colorSpace_.description());
    setStage(note + ". Press Render.");
    statusBar()->showMessage(note + " in " + QDir::toNativeSeparators(dir));
    for (int i = 0; i < frameList_->count(); ++i)
        if (frameList_->item(i)->data(Qt::UserRole).toInt() == frames_.size() / 2) { frameList_->setCurrentRow(i); break; }
    // the middle frame is selected (shown in the viewer) but the list opens at its first frame: setCurrentRow
    // scrolled it to the middle, and so did the list's deferred layout once the rows had their height
    frameList_->scrollToTop();
    QTimer::singleShot(0, frameList_, &QListWidget::scrollToTop);
    // the thumbnails' read fills the frame cache (0.6.24): the stack is resident when Render is pressed
    warmCache();
    thumbs_.start(frames_, 144);
    recent_.removeAll(dir);
    recent_.prepend(dir);
    while (recent_.size() > kMaxRecent) recent_.removeLast();
    updateRecent();
}

// The thumbnail loader reads every frame from disk; it is stopped for the duration of a render (it
// competed with the engine's readers for the disk and the frames' memory) and resumed afterwards.
void MainWindow::resumeThumbnails() {
    QStringList files;
    QList<int> idx;
    for (int i = 0; i < frames_.size(); ++i)
        if (!thumbsDone_.contains(i)) { files << frames_[i]; idx << i; }
    if (files.isEmpty()) return;
    warmCache();
    thumbs_.start(files, 144, idx);
}

// The frame cache takes the folder's frames as its set and a budget from the machine's free memory, and the
// thumbnail loader reads into it (the frames were read once for the thumbnails and again for
// the render). With the cache switched off in Performance the thumbnails read as before.
void MainWindow::warmCache() {
    bool on = cacheFrames_ && cacheFrames_->isChecked() && !worker_.running();
    if (on) worker_.prepareCache(frames_);
    thumbs_.setCache(on ? worker_.cache() : nullptr);
}

void MainWindow::onThumbnail(int index, QImage image) {
    if (index < 0 || index >= frames_.size()) return;
    thumbsDone_.insert(index);
    if (image.isNull()) {   // the file could not be read for its thumbnail: the row says so, and the render will too
        for (int r = 0; r < frameList_->count(); ++r)
            if (frameList_->item(r)->data(Qt::UserRole).toInt() == index) frameList_->item(r)->setToolTip("This file could not be read for its thumbnail; a render will stop at it. Untick it to leave it out.");
        return;
    }
    QIcon icon(QPixmap::fromImage(forDisplay(image)));
    for (int r = 0; r < frameList_->count(); ++r)   // every row showing this frame (a frame can be listed more than once)
        if (frameList_->item(r)->data(Qt::UserRole).toInt() == index) frameList_->item(r)->setIcon(icon);
    for (QListWidgetItem* it : parked_) if (it->data(Qt::UserRole).toInt() == index) it->setIcon(icon);   // a removed row that Undo may bring back
}

// Right-click on a frame: add it to the stack again, remove a
// copy, or move it; the list order is the stack order, so "move to top" makes it the first frame.
void MainWindow::frameMenu(const QPoint& pos) {
    QListWidgetItem* it = frameList_->itemAt(pos);
    if (!it || worker_.running()) return;
    int idx = it->data(Qt::UserRole).toInt();
    if (idx < 0) {   // a greyed file: not a frame, so all there is to do with it is to take it out of the list
        QMenu menu(this);
        QAction* one = menu.addAction("Remove from the list");
        QAction* all = menu.addAction("Remove every greyed file from the list");
        QAction* chosen = menu.exec(frameList_->viewport()->mapToGlobal(pos));
        QList<QListWidgetItem*> rows;
        if (chosen == one) rows << it;
        else if (chosen == all)
            for (int r = 0; r < frameList_->count(); ++r)
                if (frameList_->item(r)->data(Qt::UserRole).toInt() < 0) rows << frameList_->item(r);
        removeFrameRows(rows);
        return;
    }
    // the rows the menu acts on: the selection when the click was on one of several selected rows, else the row clicked
    QList<QListWidgetItem*> picked = frameList_->selectedItems();
    if (picked.size() < 2 || !picked.contains(it)) picked = {it};
    QMenu menu(this);
    QAction* show = menu.addAction("Show in the compare window");
    menu.addSeparator();
    QAction* again = menu.addAction("Add this frame again (after this one)");
    QAction* remove = menu.addAction(picked.size() > 1 ? QString("Remove these %1 rows from the list").arg(picked.size()) : QString("Remove from the list"));
    remove->setToolTip("The file stays on disk; opening the folder again lists it.");
    menu.addSeparator();
    QAction* top = menu.addAction("Move to top (first frame)");
    QAction* bottom = menu.addAction("Move to bottom (last frame)");
    QAction* reverse = menu.addAction("Reverse the whole order");
    menu.addSeparator();
    QAction* tickAll = menu.addAction("Tick all frames");
    QAction* untickAbove = menu.addAction("Untick the frames above this one");
    QAction* untickBelow = menu.addAction("Untick the frames below this one");
    menu.addSeparator();
    QAction* byName = menu.addAction("Sort by name");
    QAction* byTime = menu.addAction("Sort by time taken");
    menu.addSeparator();
    menu.addAction(undoList_);
    menu.addAction(redoList_);
    QAction* chosen = menu.exec(frameList_->viewport()->mapToGlobal(pos));
    if (!chosen || chosen == undoList_ || chosen == redoList_) return;
    if (chosen == show) { twoUp(); if (twoUp_) twoUp_->showFrame(frames_[idx]); return; }   // lined up with the render, when it is one of its frames
    int row = frameList_->row(it);
    if (chosen == byName || chosen == byTime) { sortFrames(chosen == byTime); return; }
    listCommand_ = true;
    if (chosen == again) {
        QListWidgetItem* c = new QListWidgetItem(QFileInfo(frames_[idx]).fileName() + "  (again)");
        c->setSizeHint(it->sizeHint());
        c->setIcon(it->icon());
        c->setFlags(it->flags());
        c->setCheckState(Qt::Checked);
        c->setData(Qt::UserRole, idx);
        c->setToolTip("A second copy of this frame in the stack. Right-click to remove it.");
        frameList_->insertItem(row + 1, c);
        syncAllFramesBox();   // (a ticked row no check has measured: Check frames shows it)
    } else if (chosen == remove) {
        removeFrameRows(picked);
    } else if (chosen == top || chosen == bottom) {
        QListWidgetItem* moved = frameList_->takeItem(row);
        frameList_->insertItem(chosen == top ? 0 : frameList_->count(), moved);
        frameList_->setCurrentItem(moved);
    } else if (chosen == reverse) {
        reverseFrames();
    } else {
        for (int r = 0; r < frameList_->count(); ++r) {
            QListWidgetItem* o = frameList_->item(r);
            if (o->data(Qt::UserRole).toInt() < 0 || o->data(kDustRowRole).toBool()) continue;
            if (chosen == tickAll) o->setCheckState(Qt::Checked);
            else if (chosen == untickAbove && r < row) o->setCheckState(Qt::Unchecked);
            else if (chosen == untickBelow && r > row) o->setCheckState(Qt::Unchecked);
        }
    }
}

// Rows out of the list: frames (they leave the stack; a frame's second copy is a row like any other) and greyed
// files alike. Nothing is deleted on disk, and opening the folder again lists every file. The rows are parked, not
// deleted (Undo puts them back, and the last render's rows stay valid); the flagged lists (Drop shifted / soft /
// warped untick and count them) let go of them.
void MainWindow::removeFrameRows(const QList<QListWidgetItem*>& rows) {
    if (rows.isEmpty()) return;
    if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); return; }
    int frames = 0, other = 0;
    const int at = frameList_->row(rows.first());
    {
        const QSignalBlocker quiet(frameList_);   // (each row taken would show its neighbour at full resolution)
        for (QListWidgetItem* gone : rows) {
            const int r = frameList_->row(gone);
            if (r < 0) continue;
            (gone->data(Qt::UserRole).toInt() >= 0 ? frames : other)++;
            shifted_.removeAll(gone);
            soft_.removeAll(gone);
            warped_.removeAll(gone);
            gone->setSelected(false);
            parked_ << frameList_->takeItem(r);
        }
    }
    if (!frames && !other) return;
    listCommand_ = true;
    dropShifted_->setEnabled(!shifted_.isEmpty());
    dropSoft_->setEnabled(!soft_.isEmpty());
    dropWarped_->setEnabled(!warped_.isEmpty());
    if (frameList_->count()) {
        frameList_->setCurrentRow(std::min(std::max(at, 0), frameList_->count() - 1));
        showFrame(frameList_->currentRow());
    }
    syncAllFramesBox();
    QStringList what;
    if (frames) what << QString("%1 frame%2").arg(frames).arg(frames == 1 ? "" : "s");
    if (other) what << QString("%1 greyed file%2").arg(other).arg(other == 1 ? "" : "s");
    note(what.join(" and ") + " taken out of the list (the files stay on disk). Ctrl+Z puts them back.", 8000);
}

void MainWindow::removeSelectedFrames() {
    const QList<QListWidgetItem*> rows = frameList_->selectedItems();
    if (rows.isEmpty()) { note("Select the rows to remove first (Ctrl + click and Shift + click select several).", 5000); return; }
    removeFrameRows(rows);
}

void MainWindow::reverseFrames() {
    if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); return; }
    if (frameList_->count() < 2) return;
    listCommand_ = true;
    QListWidgetItem* current = frameList_->currentItem();
    {
        const QSignalBlocker quiet(frameList_);
        QList<QListWidgetItem*> items;
        while (frameList_->count()) items.prepend(frameList_->takeItem(0));
        for (QListWidgetItem* i : items) frameList_->addItem(i);
        if (current) frameList_->setCurrentItem(current);
    }
    if (current) frameList_->scrollToItem(current);
    note("The order of the frames reversed. Ctrl+Z puts it back.", 6000);
}

// ---- Undo for the list

MainWindow::ListState MainWindow::listState() const {
    ListState s;
    const int n = frameList_->count();
    s.rows.reserve(n);
    s.ticks.reserve(n);
    for (int r = 0; r < n; ++r) {
        QListWidgetItem* it = frameList_->item(r);
        s.rows << it;
        // a greyed file and the dust map's row have no tick of the user's
        s.ticks << (it->data(Qt::UserRole).toInt() < 0 || it->data(kDustRowRole).toBool() ? -1 : (int)it->checkState());
    }
    return s;
}

// Called once the event that changed the list is over (listWatch_), and before a step of Undo. A render's labels,
// tints and thumbnails change rows too, but neither their order nor their ticks: those end here.
void MainWindow::listChanged() {
    ListState now = listState();
    const bool command = listCommand_;
    listCommand_ = false;
    if (now == listNow_) return;
    const bool reordered = now.rows != listNow_.rows && now.rows.size() == listNow_.rows.size();
    if (!listNow_.rows.isEmpty()) {
        listUndo_ << listNow_;
        if (listUndo_.size() > 200) listUndo_.removeFirst();
        listRedo_.clear();
    }
    listNow_ = std::move(now);
    undoList_->setEnabled(!listUndo_.isEmpty());
    redoList_->setEnabled(false);
    // a row dragged, on purpose or not: the order is the stack order, so say that it changed and how to get it back
    if (reordered && !command && !worker_.running()) note("The order of the frames changed (a row was dragged). Ctrl+Z puts it back.", 8000);
}

void MainWindow::applyListState(const ListState& s) {
    QListWidgetItem* current = frameList_->currentItem();
    {
        const QSignalBlocker quiet(frameList_);
        QList<QListWidgetItem*> was;
        while (frameList_->count()) was << frameList_->takeItem(0);
        for (QListWidgetItem* it : was)
            if (!s.rows.contains(it)) {   // a row this state does not have (added again, or removed in it): parked
                parked_ << it;
                shifted_.removeAll(it);
                soft_.removeAll(it);
                warped_.removeAll(it);
            }
        for (int i = 0; i < s.rows.size(); ++i) {
            QListWidgetItem* it = s.rows[i];
            parked_.removeAll(it);
            frameList_->addItem(it);
            if (s.ticks[i] >= 0 && it->data(Qt::UserRole).toInt() >= 0 && !it->data(kDustRowRole).toBool()) it->setCheckState((Qt::CheckState)s.ticks[i]);
        }
        if (current && frameList_->row(current) >= 0) frameList_->setCurrentItem(current);
        else if (frameList_->count()) frameList_->setCurrentRow(0);
    }
    if (QListWidgetItem* c = frameList_->currentItem()) {
        frameList_->scrollToItem(c);
        if (c != current) showFrame(frameList_->currentRow());
    }
    dropShifted_->setEnabled(!shifted_.isEmpty());
    dropSoft_->setEnabled(!soft_.isEmpty());
    dropWarped_->setEnabled(!warped_.isEmpty());
    syncAllFramesBox();
}

void MainWindow::stepList(bool redo) {
    if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); return; }
    listChanged();   // a change not yet looked at
    QList<ListState>& from = redo ? listRedo_ : listUndo_;
    QList<ListState>& to = redo ? listUndo_ : listRedo_;
    if (from.isEmpty()) { note(redo ? "Nothing to redo in the frame list." : "Nothing to undo in the frame list.", 4000); return; }
    const ListState before = listNow_;
    to << before;
    applyListState(from.takeLast());
    listNow_ = listState();
    listCommand_ = false;
    undoList_->setEnabled(!listUndo_.isEmpty());
    redoList_->setEnabled(!listRedo_.isEmpty());
    const int rows = listNow_.rows.size() - before.rows.size();
    int ticks = 0;
    if (!rows && listNow_.rows == before.rows)
        for (int i = 0; i < listNow_.ticks.size(); ++i) ticks += listNow_.ticks[i] != before.ticks[i];
    const QString what = rows > 0 ? QString("%1 row%2 back in the list").arg(rows).arg(rows == 1 ? "" : "s")
                         : rows < 0 ? QString("%1 row%2 out of the list again").arg(-rows).arg(rows == -1 ? "" : "s")
                         : ticks ? QString(redo ? "the ticks of %1 frame%2 changed again" : "the ticks of %1 frame%2 as they were").arg(ticks).arg(ticks == 1 ? "" : "s")
                                 : QString(redo ? "the frames in the changed order again" : "the order of the frames as it was");
    note(QString(redo ? "Redone: %1." : "Undone: %1.").arg(what) + (redo ? "" : " Ctrl+Y does it again."), 6000);
}

void MainWindow::resetListHistory() {
    listWatch_.stop();
    listUndo_.clear();
    listRedo_.clear();
    listNow_ = ListState();
    listCommand_ = false;
    qDeleteAll(parked_);
    parked_.clear();
    labelled_.clear();
    if (undoList_) undoList_->setEnabled(false);
    if (redoList_) redoList_->setEnabled(false);
}

// Developer aid (--regions "fl,..."): what the list's buttons, keys and a drag do, without a mouse. The answer is
// the list as it stands: the rows' names in order (a dot after an unticked one, brackets round a greyed one), then
// how many steps Undo and Redo hold.
QString MainWindow::testFrameList(const QStringList& f) {
    auto rowOf = [this](const QString& name) -> QListWidgetItem* {
        for (int r = 0; r < frameList_->count(); ++r) if (frameList_->item(r)->text().startsWith(name)) return frameList_->item(r);
        return nullptr;
    };
    listChanged();
    const QString c = f.value(0);
    if (c == "sel") {
        frameList_->clearSelection();
        for (const QString& n : f.mid(1)) if (QListWidgetItem* it = rowOf(n)) it->setSelected(true);
    } else if (c == "rm") removeSelectedFrames();
    else if (c == "rmgrey") {
        QList<QListWidgetItem*> rows;
        for (int r = 0; r < frameList_->count(); ++r) if (frameList_->item(r)->data(Qt::UserRole).toInt() < 0) rows << frameList_->item(r);
        removeFrameRows(rows);
    } else if (c == "mv" && f.size() == 3) {   // what a drop does: QListView::dropEvent moves the row in the model
        if (QListWidgetItem* it = rowOf(f[1])) frameList_->model()->moveRow(QModelIndex(), frameList_->row(it), QModelIndex(), f[2].toInt());
    } else if (c == "untick" && f.size() == 2) { if (QListWidgetItem* it = rowOf(f[1])) it->setCheckState(Qt::Unchecked); }
    else if (c == "sort" && f.size() == 2) sortFrames(f[1].toInt() != 0);
    else if (c == "rev") reverseFrames();
    else if (c == "undo") stepList(false);
    else if (c == "redo") stepList(true);
    listChanged();
    QStringList names;
    for (int r = 0; r < frameList_->count(); ++r) {
        QListWidgetItem* it = frameList_->item(r);
        QString n = it->text().section(' ', 0, 0);
        n = QFileInfo(n).completeBaseName().right(4);
        if (it->data(Qt::UserRole).toInt() < 0) n = "[" + n + "]";
        else if (it->checkState() != Qt::Checked) n += ".";
        names << n;
    }
    return QString("%1 | undo %2 redo %3 parked %4 | %5").arg(names.join(' ')).arg(listUndo_.size()).arg(listRedo_.size()).arg(parked_.size()).arg(statusBar()->currentMessage());
}

// The live view: while frames stream (reading, pass 1 forward, pass 2 backward,
// pass 3 forward) the left pane shows each frame as it is processed (raw while
// reading, so the stack's wobble is visible, then warped onto the output grid)
// and the right pane what is being built from them.
void MainWindow::updateViewWindow() {
    QRectF scene = view_->sceneRect();
    if (scene.isEmpty()) return;
    QRectF vis = view_->fitted() ? scene : view_->visibleSceneRect();
    std::lock_guard<std::mutex> lk(viewWinM_);
    viewFrac_ = QRectF(vis.x() / scene.width(), vis.y() / scene.height(), vis.width() / scene.width(), vis.height() / scene.height());
    viewSpan_ = scene.width() * view_->zoom() * view_->devicePixelRatioF();
}

// A job that ends with no output to show (a sweep, a render cancelled or failed) left in the pane what it had put
// there for the moment: the small preview of the last variant's B (a quarter of the output's size, which a render
// replaces with the output itself when it ends), or the last live view (made for the half-width pane of the run).
// Either looked like the image at a much lower resolution, and stayed until a frame or an output was clicked. What
// the pane showed before comes back: the output on its tab, or else the frame selected in the list (or the one last
// seen), read at full resolution.
void MainWindow::restoreViewAfterJob() {
    if (!paneLive_ || batchRunning_) return;   // (a batch opens its next folder at once)
    if (result_ && result_->rc == 0 && tabs_->count() > 0 && tabs_->currentIndex() >= 0 && !outputImage(tabs_->tabText(tabs_->currentIndex())).isNull()) {
        showOutput(tabs_->currentIndex());
        return;
    }
    int row = frameList_->currentItem() ? frameList_->currentItem()->data(Qt::UserRole).toInt() : -1;
    if (row < 0 || row >= frames_.size()) row = lastLiveFrame_;
    if (row < 0 || row >= frames_.size()) return;
    pendingFrame_ = row;
    statusBar()->showMessage(QString("%1 — loading at full resolution…").arg(QFileInfo(frames_[row]).fileName()));
    frameLoader_.start({frames_[row]}, 1 << 20);
}

void MainWindow::setViewScale(double frac) {
    viewFovFrac_ = frac;
    applyViewScale();
}

// Field of view is the width of one whole frame at the reference depth; an image that shows a share of that width
// (an output after the crop) stands for that share of it. The right pane always shows the outputs' grid.
void MainWindow::applyViewScale() {
    const double um = fov_->value() * 1000.0;
    view_->setSceneWidthUm(um > 0 ? um * viewFovFrac_ : 0);
    liveView_->setSceneWidthUm(um > 0 ? um * outFovFrac_ : 0);
    if (twoUp_) {   // the two-up viewer: the outputs' scale, for images of the outputs' size
        QSize size;
        if (result_ && result_->rc == 0 && !result_->result.names.empty()) size = outputImage(QString::fromStdString(result_->result.names.front())).size();
        twoUp_->setScale(um > 0 && size.isValid() ? um * outFovFrac_ : 0, size);
    }
}

// The live view's buffer for the run that is about to start: what this screen can show (its own pixels, so a 4K
// display scaled 150 % counts as 4K), between 4 and 9 Mpx. A fixed 4 Mpx was less than a large window shows.
void MainWindow::prepareLiveView() {
    updateViewWindow();
    size_t px = 4000000;
    if (QScreen* sc = screen()) {
        const QSize s = sc->size() * sc->devicePixelRatio();
        px = std::clamp<size_t>((size_t)s.width() * s.height(), 4000000, 9000000);
    }
    {
        std::lock_guard<std::mutex> lk(viewWinM_);
        viewMaxPx_ = px;
    }
    worker_.setViewMaxPx(px);
}

// the live view: the player's next frame of the sweep, already 8-bit and in sRGB (LivePlayer, its own thread);
// win / full say which part of the frame the image shows
void MainWindow::onLiveView(int k, QImage image, QRect win, QSize full) {
    if (image.isNull() || (bench_ && bench_->running()) || k < 0 || k >= jobItems_.size()) return;
    if (!worker_.running()) return;   // a view that was under way when the job ended: what the job left on show stays
    liveItem_ = jobItems_[k];   // the job's frame -> its row (rows may be reordered or duplicated)
    static const bool logViews = (stackcore::test_env("XLAMINA_LOG_VIEWS") != nullptr);   // developer aid: the sweep's order and pace in the log
    if (logViews) onLog(QString("view: frame %1 at %2 ms, %3x%4 of %5x%6 at (%7,%8)").arg(k).arg(elapsed_.elapsed()).arg(image.width()).arg(image.height()).arg(full.width()).arg(full.height()).arg(win.x()).arg(win.y()));
    k = liveItem_->data(Qt::UserRole).toInt();   // the folder's frame
    lastLiveFrame_ = k;
    paneLive_ = true;
    current_ = "frame";
    depthBar_->hide();
    if (full.isValid() && win.isValid() && (win.size() != full || image.size() != full)) view_->setLiveWindow(image, win, full);
    else view_->setImage(image, true);
    // a frame as it was read is the whole field of view; one warped onto the output's grid is the crop's share of it
    if (full.isValid() && jobFrameW_ > 0) {
        const bool raw = full.width() == jobFrameW_;
        const double frac = raw ? 1.0 : full.width() / jobScale_ / jobFrameW_;
        if (!raw) outFovFrac_ = frac;
        setViewScale(frac);
    } else setViewScale(0);
    // the count is the progress signal's (progressStatus_); the view only says which frame is on screen
    QString name = k >= 0 && k < frames_.size() ? QFileInfo(frames_[k]).fileName() : QString();
    view_->setLabel(name);   // (the pane kept the name of the frame it showed before the render, whatever frame went by)
    if (!noteHeld()) statusBar()->showMessage(name.isEmpty() ? progressStatus_ : QString("%1 — on screen: %2").arg(progressStatus_, name));
}

void MainWindow::showFrame(int listRow) {
    if (selecting_ || listRow < 0 || listRow >= frameList_->count() || worker_.running()) return;
    int row = frameList_->item(listRow)->data(Qt::UserRole).toInt();
    if (row < 0 || row >= frames_.size()) return;
    // the source frame at full resolution, read on a thread. The image on screen stays until it
    // arrives (showing the thumbnail meanwhile pixelated the view and moved it, which made
    // frame-to-frame comparison impossible); only an empty view gets the thumbnail
    pendingFrame_ = row;
    QIcon icon = frameList_->item(listRow)->icon();
    if (view_->image().isNull() && !icon.isNull()) { current_ = "frame"; view_->setImage(icon.pixmap(icon.availableSizes().value(0)).toImage(), false); setViewScale(1.0); }
    statusBar()->showMessage(QString("%1 — loading at full resolution…").arg(QFileInfo(frames_[row]).fileName()));
    frameLoader_.start({frames_[row]}, 1 << 20);
}

void MainWindow::onFullFrame(int index, QImage image) {
    if (index != 0 || pendingFrame_ < 0 || pendingFrame_ >= frames_.size() || worker_.running()) return;
    if (image.isNull()) {   // (the status bar stayed on "loading at full resolution…" for ever)
        note(QString("%1 could not be read (is the drive still connected? is the file complete?)").arg(QFileInfo(frames_[pendingFrame_]).fileName()), 10000);
        return;
    }
    current_ = "frame";
    paneLive_ = false;
    depthBar_->hide();
    view_->setPrecise(false);
    view_->setCursorNote({});
    if (hoverFrame_ >= 0) { hoverFrame_ = -1; updateDepthHighlight(); }
    view_->setOverlay(QImage());
    highlightOn_ = false;
    view_->setImage(forDisplay(image), true);
    setViewScale(1.0);   // a source frame: the whole field of view
    setMeasureSpace(QRectF(0, 0, 1, 1));
    view_->setLabel(QFileInfo(frames_[pendingFrame_]).fileName());
    statusBar()->showMessage(QString("%1 — %2 x %3 (full resolution)").arg(QFileInfo(frames_[pendingFrame_]).fileName()).arg(image.width()).arg(image.height()));
}

// ----------------------------------------------------------------------------- comparison images

// Another stacker's output as a tab beside xLamina's, so the two can be flipped at the
// same zoom and position. Uncompressed TIFFs go through the engine's reader; anything else through Qt.
void MainWindow::addComparison() {
    QString start = result_ ? result_->outDir : folder_;
    QString fn = QFileDialog::getOpenFileName(this, "Comparison image", start, "Images (*.tif *.tiff *.jpg *.jpeg *.png);;All files (*)");
    if (fn.isEmpty()) return;
    QString name = QFileInfo(fn).fileName();
    TiffInfo info = tiff_probe(fn.toStdWString());
    comparePaths_[name] = fn;
    if (info.ok() && info.samples >= 3) {
        pendingCompare_ = name;
        statusBar()->showMessage(QString("%1 — loading…").arg(name));
        compareLoader_.start({fn}, 1 << 20);
        return;
    }
    QString why;
    QImage img = readImageViaWindows(fn, &why);   // decoded by Windows, not by a decoder shipped with the program
    if (img.isNull()) { comparePaths_.remove(name); QMessageBox::warning(this, "xLamina", QString("Could not read %1:\n%2").arg(fn, why)); return; }
    compare_[name] = img;
    rebuildTabs();
    tabs_->setCurrentIndex(tabs_->count() - 1);
    showOutput(tabs_->currentIndex());
}

// the two-up viewer, fed with whatever this window holds: the last render's outputs and the comparison images
void MainWindow::twoUp() {
    if (!twoUp_) {
        twoUp_ = new CompareWindow(this);
        connect(twoUp_, &CompareWindow::depthStyleChanged, this, [this](DepthStyle st) { setDepthStyle(st, true); });
        connect(twoUp_, &CompareWindow::refineRequested, this, &MainWindow::refineRegions);
        connect(twoUp_, &CompareWindow::compositeRequested, this, &MainWindow::makeComposite);
        connect(twoUp_, &CompareWindow::helpRequested, this, [this](const QString& section) { openManual(section); });
        connect(twoUp_, &CompareWindow::feedRequested, this, &MainWindow::feedCompare);   // outputs removed from its list, wanted again
        connect(twoUp_, &CompareWindow::refineCancelRequested, this, [this] { if (worker_.running()) worker_.cancel(); });
        connect(&worker_, &Worker::progress, twoUp_, &CompareWindow::regionsProgress);
        connect(twoUp_, &CompareWindow::unitsChanged, this, &MainWindow::setUnits);
        twoUp_->setGpuIdle([this] { return !worker_.running() && !(bench_ && bench_->running()); });
        twoUp_->setUnits(view_->measureUnit(), view_->barUnit());
        for (int i = 0; i < kNumOutputs; ++i) twoUp_->setMethodHelp(kOutputs[i], kOutputHelp[i]);
        showOutputBoxes();   // the methods on offer
    }
    feedCompare();
    twoUp_->show();
    twoUp_->raise();
    twoUp_->activateWindow();
    if (result_ && result_->rc == 0 && !current_.isEmpty() && current_ != "frame") twoUp_->select(0, current_);
}

// What this window holds goes to the compare window: the last render (its outputs, its depth map, its frames for
// Refine and Frame here) and the comparison images. Called when the window is opened, and when a render finishes
// while it is open: it then takes the new outputs at once, and keeps the earlier ones under their render's time.
void MainWindow::feedCompare() {
    if (!twoUp_) return;
    twoUp_->setRender(result_ && result_->rc == 0 ? result_ : nullptr, colorSpace_);   // Refine renders regions of its outputs again
    if (result_ && result_->rc == 0) {
        for (const auto& n : result_->result.names) {   // (the file's name is for what Save result offers; the 16-bit data are the render's own)
            const QString name = QString::fromStdString(n);
            twoUp_->addOutput(name, outputImage(name), QDir(result_->outDir).filePath(name + ".tif"));
        }
    }
    // a comparison image with its file: retouching reads the file's 16 bits and its colour profile
    for (auto it = compare_.begin(); it != compare_.end(); ++it) twoUp_->addImage(it.key(), it.value(), "comparison image", comparePaths_.value(it.key()));
    twoUp_->setDepth(developer_ && hasDepth() ? result_ : nullptr, depthStyle_);   // the depth map, with the developer controls
    twoUp_->setScaleBar(appSettings().value("ui/scaleBar", true).toBool());
    applyViewScale();
}

// the Retouch button above the view: the two-up viewer with retouching on (it needs an image in each pane)
void MainWindow::retouch() {
    twoUp();
    if (twoUp_) twoUp_->setRetouch(true);
}

void MainWindow::openSweep() {
    QString start = result_ ? QFileInfo(result_->outDir).absolutePath() : folder_;
    QString d = QFileDialog::getExistingDirectory(this, "Sweep folder (holds sweep.json)", start);
    if (d.isEmpty()) return;
    twoUp();
    twoUp_->openSweep(d);
}

// a sweep from the panel's settings: the dialog picks what varies, the worker renders, onFinished opens the viewer
void MainWindow::runSweep() {
    if (folder_.isEmpty()) { chooseFolder(); if (folder_.isEmpty()) return; }
    if (worker_.running()) { note(busyWhat() + "; start the sweep when it has finished.", 4000); return; }
    if (bench_ && bench_->running()) { note("The benchmark is running: stop it first.", 4000); return; }
    JobOptions jo;
    if (!buildJob(jo, false)) return;
    if (builtItems_.size() < 2) { QMessageBox::information(this, "xLamina", "A stack needs at least 2 ticked frames."); return; }
    jo.stack.outputs = {"B"};
    jo.stack.diagnostics = false;
    QString base = outDir_->text().isEmpty() ? folder_ + "_stacker" : outDir_->text();
    SweepDialog::Timing took;   // the last render's times, when it was of these frames
    if (result_ && result_->rc == 0 && result_->align.paths.size() == jo.align.paths.size()) {
        const auto& R = result_->result;
        took = {result_->align.seconds, R.pass1_seconds, R.depth_seconds + R.refine_seconds + R.compose_seconds + R.finalize_seconds + R.write_seconds};
    }
    SweepDialog dlg(jo.stack, base + "_sweep", took, this);
    if (dlg.exec() != QDialog::Accepted) return;
    std::vector<SweepVariant> vars = dlg.variants();
    if (vars.empty()) return;
    const QString placed = placeOutputs(jo, dlg.outDir(), true);
    startSweep(jo, vars, QString::fromStdString(jo.out));
    if (!placed.isEmpty()) note(placed, 15000);
}

// Developer aid (xLamina FOLDER --sweep-test, after the render when --render or --render-in is given too): a sweep of
// two variants without the dialog. What the main pane holds is written to the session's log when the sweep ends and
// again a few seconds later, then the window closes.
void MainWindow::testSweep(bool afterRender) {
    QTimer* t = new QTimer(this);
    connect(t, &QTimer::timeout, this, [this, t, afterRender] {
        if (worker_.running() || folder_.isEmpty() || (afterRender && !result_)) return;
        t->stop();
        JobOptions jo;
        if (!buildJob(jo, false) || builtItems_.size() < 2) { DiagLog::write("sweep test: no stack to sweep"); close(); return; }
        jo.stack.outputs = {"B"};
        jo.stack.diagnostics = false;
        std::vector<SweepVariant> vars(2);
        vars[0].name = "base";
        vars[1].name = "c-radius-2";
        vars[1].options = {{"--c-radius", "2"}};
        placeOutputs(jo, (outDir_->text().isEmpty() ? folder_ + "_stacker" : outDir_->text()) + "_sweep", true);
        startSweep(jo, vars, QString::fromStdString(jo.out));
        auto say = [this](const QString& when) {
            DiagLog::write(QString("sweep test, %1: the pane holds %2, %3 x %4; status \"%5\"").arg(when, view_->liveWindowShown() ? "a live view" : "an image")
                               .arg(view_->image().width()).arg(view_->image().height()).arg(statusBar()->currentMessage()));
        };
        QTimer* done = new QTimer(this);
        connect(done, &QTimer::timeout, this, [this, done, say] {
            if (worker_.running()) return;
            done->stop();
            QTimer::singleShot(200, this, [say] { say("as the sweep ended"); });   // (once the window has heard of it)
            QTimer::singleShot(4000, this, [this, say] { say("4 s later"); close(); });
        });
        done->start(100);
    });
    t->start(500);
}

QString MainWindow::testStage() const {
    int ticked = 0, grey = 0;
    for (int r = 0; r < frameList_->count(); ++r) {
        ticked += frameList_->item(r)->checkState() == Qt::Checked;
        grey += frameList_->item(r)->foreground().color() == QColor(Qt::gray);
    }
    return QString("%1 | status \"%2\" | %3 of %4 rows ticked, %5 grey | fov %6 (last %7) | tag %8 | %9")
        .arg(stage_->text(), statusBar()->currentMessage()).arg(ticked).arg(frameList_->count()).arg(grey).arg(fov_->value()).arg(lastFov_)
        .arg(result_ ? result_->settingsTag : QString("-"), geometry_->text().section('\n', 0, 0));
}

// Developer aid (--zoom-test Z): the main view at zoom Z a few seconds into each job, for a look at the live view
// of a part of the frame.
void MainWindow::testZoom(double z) {
    QTimer* t = new QTimer(this);
    connect(t, &QTimer::timeout, this, [this, z, was = std::make_shared<bool>(false)] {
        const bool now = worker_.running();
        if (now && !*was) QTimer::singleShot(12000, this, [this, z] { if (worker_.running()) view_->zoomTo(z); });
        *was = now;
    });
    t->start(200);
}

void MainWindow::startSweep(const JobOptions& jo, const std::vector<SweepVariant>& vars, const QString& outDir) {
    jobItems_ = builtItems_;   // the live view's frames are the sweep's rows (the last render's file tag stays its own)
    if (!jo.stack.cache_frames) worker_.releaseCache();
    thumbs_.stop();   // resumed in onFinished
    log_->clear();
    liveView_->hide();
    saveSettings();
    setBusy(true);
    stageText_ = "starting the sweep";
    elapsed_.start();
    tick_.start();
    if (hwDock_) hwDock_->raise();   // the hardware panel to the front for the run
    liveItem_ = markedItem_ = nullptr;
    lastLiveFrame_ = -1;
    lastView_.invalidate();
    listTick_.start();
    int live = liveRes_->currentData().toInt();
    logRunStart(QString("sweep of %1 variants").arg(vars.size()), jo);
    prepareLiveView();
    worker_.startSweep(jo, vars, outDir, live > 0 ? live : 12);
}

void MainWindow::setUnits(int measure, int bar) {
    measure = std::clamp(measure, 0, (int)ImageView::UnitCount - 1);
    bar = std::clamp(bar, 0, (int)ImageView::UnitCount - 1);
    for (ImageView* v : {view_, liveView_}) { v->setMeasureUnit(measure); v->setBarUnit(bar); }
    if (twoUp_) twoUp_->setUnits(measure, bar);
    if (measure < measureUnitActs_.size()) measureUnitActs_[measure]->setChecked(true);
    if (bar < barUnitActs_.size()) barUnitActs_[bar]->setChecked(true);
    if (measureUnitBox_) { QSignalBlocker b(measureUnitBox_); measureUnitBox_->setCurrentIndex(measure); }
    QSettings s = appSettings();
    if (s.value("ui/measureUnit", 0).toInt() != measure) s.setValue("ui/measureUnit", measure);
    if (s.value("ui/barUnit", 0).toInt() != bar) s.setValue("ui/barUnit", bar);
}

// The two-up viewer's Make composite: the images ticked there are stacked by the worker with this panel's settings and
// the methods ticked there, as a render of them as frames would be, without the alignment; onFinished hands the outputs back.
void MainWindow::makeComposite(std::shared_ptr<CompositeJobData> job) {
    if (!twoUp_ || !job) return;
    QString why;
    if (worker_.running()) why = busyWhat() + "; make the composite when it has finished.";
    else if (bench_ && bench_->running()) why = "The benchmark is running; stop it first.";
    if (!why.isEmpty()) { twoUp_->compositeFailedToStart(why); return; }
    // the panel's settings; the render's own rows and file tag stay as they are (they change when a render starts)
    JobOptions jo;
    buildJob(jo, false);
    if (!job->outputs.isEmpty()) {   // the methods ticked beside the button, not the Render panel's outputs
        jo.stack.outputs.clear();
        for (const QString& o : job->outputs) jo.stack.outputs.push_back(o.toStdString());
    }
    if (jo.stack.outputs.empty()) jo.stack.outputs = {"B"};
    QStringList outs;
    for (const auto& o : jo.stack.outputs) outs << QString::fromStdString(o);
    thumbs_.stop();   // resumed in onFinished
    liveView_->hide();
    DiagLog::runStart("composite", {QString("%1: %2 image(s), outputs %3").arg(job->label).arg(job->paths.size()).arg(outs.join(","))});
    setBusy(true);
    stageText_ = "making a composite";
    elapsed_.start();
    tick_.start();
    liveItem_ = markedItem_ = nullptr;
    worker_.startComposite(jo, job);
}

// The two-up viewer's Refine: the regions marked on one of the render's outputs are rendered again by the worker (run_region), from
// the frames the render left in memory; onFinished hands the tiles back to the viewer.
void MainWindow::refineRegions(std::shared_ptr<RegionJobData> job) {
    if (!twoUp_ || !job) return;
    QString why;
    if (worker_.running()) why = busyWhat() + "; press Refine when it has finished.";
    else if (bench_ && bench_->running()) why = "The benchmark is running; stop it first.";
    else if (!result_ || job->render != result_ || !result_->stack)
        why = "This image is not the last render's any more (another render, or another folder, came after it): leave Retouch, press Compare in the main window, and mark the regions again.";
    if (!why.isEmpty()) { twoUp_->refineFailedToStart(why); return; }
    if (!result_->stack->cache_frames) worker_.releaseCache();
    thumbs_.stop();   // resumed in onFinished
    liveView_->hide();
    size_t variants = 0;
    for (const auto& t : job->tiles) variants += t.variants.size();
    DiagLog::runStart("refine", {QString("%1 tile(s), %2 variant(s) of the render in \"%3\"").arg(job->tiles.size()).arg(variants).arg(QFileInfo(result_->outDir).fileName())});
    setBusy(true);
    stageText_ = "refining regions";
    elapsed_.start();
    tick_.start();
    liveItem_ = markedItem_ = nullptr;
    worker_.startRegions(job);
}

void MainWindow::testCheck(const QString& file) {
    auto log = [file](const QString& line) {
        QFile f(file);
        if (f.open(QIODevice::Append | QIODevice::Text)) f.write((line + "\n").toUtf8());
    };
    QString spec = testEnv("XLAMINA_CHECK_STEPS");
    if (spec.isEmpty()) spec = "check;drop;render;render;check";
    auto steps = std::make_shared<QStringList>(spec.split(';', Qt::SkipEmptyParts));
    auto last = std::make_shared<QString>();
    QTimer* t = new QTimer(this);
    connect(t, &QTimer::timeout, this, [this, t, steps, last, log, file] {
        if (worker_.running() || frames_.isEmpty()) return;
        auto names = [](const QList<QListWidgetItem*>& rows) {
            QStringList l;
            for (QListWidgetItem* it : rows) l << it->text().section('\n', 0, 0);
            return l.join(' ');
        };
        auto ticked = [this] { int n = 0; for (int r = 0; r < frameList_->count(); ++r) n += frameList_->item(r)->checkState() == Qt::Checked; return n; };
        if (!last->isEmpty()) {   // the job that has ended: its stage line, the flags, and the render's B.tif
            QString hash = "-";
            if (last->startsWith("render") && result_ && result_->rc == 0) {
                QFile b(QDir(result_->outDir).filePath("B.tif"));
                if (b.open(QIODevice::ReadOnly)) { QCryptographicHash h(QCryptographicHash::Md5); h.addData(&b); hash = h.result().toHex(); }
            }
            log(QString("%1: %2 | shifted: %3 | soft: %4 | warped: %5 | B.tif %6 | render kept: %7").arg(*last, testStage(), names(shifted_), names(soft_), names(warped_), hash,
                                                                                                    result_ && result_->rc == 0 ? "yes" : "no"));
            last->clear();
        }
        if (steps->isEmpty()) { t->stop(); QTimer::singleShot(300, this, &QWidget::close); return; }
        const QStringList f = steps->takeFirst().split(',');
        const QString c = f.value(0);
        if (c == "check" || c == "render") {
            if (c == "check") checkFrames(); else render();
            if (worker_.running()) *last = c;
            else log(c + ": DID NOT START | " + testStage().section(" | ", 0, 0));
        }
        else if (c == "cutoff") { softCutoff_->setValue(f.value(1).toDouble()); log(QString("cutoff %1 | soft: %2").arg(f.value(1), names(soft_))); }
        else if (c == "drop") { dropShifted(); dropSoft(); dropWarped(); log(QString("drop: %1 ticked").arg(ticked())); }
        else if (c == "tickall") { tickAllFrames(); log(QString("tickall: %1 ticked").arg(ticked())); }
        else if (c == "untick") {
            for (const QString& n : f.mid(1))
                for (int r = 0; r < frameList_->count(); ++r) if (frameList_->item(r)->text().startsWith(n)) frameList_->item(r)->setCheckState(Qt::Unchecked);
            log(QString("untick: %1 ticked").arg(ticked()));
        }
        else if (c == "cancel") QTimer::singleShot(f.value(1).toInt() + 400, this, [this, log] { log("cancel pressed during: " + testStage().section(" | ", 0, 0)); cancel(); });
        else if (c == "grab") { this->grab().save(QFileInfo(file).absoluteDir().filePath(f.value(1) + ".png")); log("grab " + f.value(1)); }
        else if (c == "tip") {   // the popup of the row whose name starts with f[1], as a picture f[2].png
            for (int r = 0; r < frameList_->count(); ++r)
                if (frameList_->item(r)->text().startsWith(f.value(1))) {
                    QLabel l(frameList_->item(r)->toolTip());
                    l.setAttribute(Qt::WA_DontShowOnScreen);
                    l.setMargin(6);
                    l.adjustSize();
                    l.grab().save(QFileInfo(file).absoluteDir().filePath(f.value(2) + ".png"));
                    log("tip " + f.value(1));
                    break;
                }
        }
        else if (c == "labeltip") {   // the tooltip of the settings' names that begin with f[1]
            for (QLabel* l : findChildren<QLabel*>())
                if (l->text().remove('&').startsWith(f.value(1))) log(QString("label \"%1\": %2").arg(l->text(), l->toolTip().section('\n', 0, 0)));
        }
        // the outputs on offer: extra,NAME,1 ticks one in Preferences, box,NAME,0 a box of the Render panel, dev,0 the
        // developer controls; outs logs what is on offer and what a render would make; prefs,NAME a picture of Preferences
        else if (c == "extra") { preferences(); for (QCheckBox* b : extraBox_->findChildren<QCheckBox*>()) if (b->text() == f.value(1)) b->setChecked(f.value(2).toInt() != 0); log(f.join(',')); }
        else if (c == "box") { outputs_[f.value(1)]->setChecked(f.value(2).toInt() != 0); log(f.join(',')); }
        else if (c == "dev") { devAct_->setChecked(f.value(1).toInt() != 0); log(f.join(',')); }
        else if (c == "resetall") { resetSettings(); log(c); }
        else if (c == "outs") {
            QStringList shown, made;
            for (int i = 0; i < kNumOutputs; ++i) if (!outputs_[kOutputs[i]]->isHidden()) shown << kOutputs[i];
            for (const std::string& n : selectedOutputs()) made << QString::fromStdString(n);
            twoUp();
            log(QString("outs: panel %1 | render makes %2 | composite %3").arg(shown.join(' '), made.join(' '), twoUp_->testMethods()));
        }
        else if (c == "prefs") { preferences(); QCoreApplication::processEvents(); prefsDlg_->grab().save(QFileInfo(file).absoluteDir().filePath(f.value(1) + ".png")); log(f.join(',')); }
        else if (c == "forget") { worker_.forgetAlignment(); log("the alignment's measurements dropped"); }
        // the frame graph: graph,NAME opens it and saves its picture; graphhover,K,NAME the same with the mouse over
        // point K; graphcompare,I picks the I-th entry under Compare with and logs the table; graphdrop,K,... drops
        // those points (graphtick,K,... ticks them again)
        else if (c == "graph" || c == "graphhover") {
            frameGraph();
            if (graph_) {
                graph_->resize(1280, 960);
                QCoreApplication::processEvents();   // (its layout settled before the picture)
                if (c == "graphhover") graph_->testHover(f.value(1).toInt());
                graph_->grab().save(QFileInfo(file).absoluteDir().filePath(f.value(c == "graph" ? 1 : 2) + ".png"));
                log(QString("%1: %2 points, file %3").arg(c).arg(graph_->live().pts.size()).arg(QFileInfo(graph_->live().file).fileName()));
            } else log(c + ": no graph");
        }
        else if (c == "graphcompare" && (frameGraph(), graph_)) { graph_->testCompare(f.value(1).toInt()); log("graphcompare:\n" + graph_->testTable()); }
        else if ((c == "graphdrop" || c == "graphtick") && graph_) {
            QList<int> ks;
            for (const QString& k : f.mid(1)) ks << k.toInt();
            emit graph_->setTicks(ks, c == "graphtick");
            int dropped = 0;
            for (const auto& p : graph_->live().pts) dropped += !p.ticked;
            log(QString("%1: %2 ticked in the list, %3 hollow on the graph").arg(c).arg(ticked()).arg(dropped));
        }
    });
    t->start(400);
}

void MainWindow::testRegions(const QString& spec, const QString& dir) {
    QDir().mkpath(dir);
    auto log = [dir](const QString& line) {
        QFile f(QDir(dir).filePath("regions.log"));
        if (f.open(QIODevice::Append | QIODevice::Text)) f.write((line + "\n").toUtf8());
        DiagLog::write("regions test: " + line);
    };
    QTimer* t = new QTimer(this);
    connect(t, &QTimer::timeout, this, [this, t, spec, dir, log] {
        if (worker_.running() || !result_) return;   // the render first
        t->stop();
        if (result_->rc != 0) { log("the render failed"); close(); return; }
        twoUp();
        twoUp_->select(0, "B");
        // each step waits for the window to have drawn the one before
        auto grab = [this, dir](const QString& name) { twoUp_->grab().save(QDir(dir).filePath(name + ".png")); };
        QTimer::singleShot(1500, this, [this, spec, dir, log, grab] {
            int n = 0;
            for (const QString& one : spec.split(';', Qt::SkipEmptyParts)) {
                const QStringList f = one.split(',');
                if (f.size() == 2 && f[0] == "n") {   // "n,3": that many panes
                    twoUp_->testPanes(f[1].toInt());
                    continue;
                }
                if (f.size() == 2 && f[0] == "l") {   // "l,NAME": NAME in the left pane (the output the regions are marked on)
                    twoUp_->setRetouch(false);
                    twoUp_->select(0, f[1]);
                    continue;
                }
                if (f.size() == 2 && f[0] == "hide") {   // "hide,1" / "hide,0": the frames out of the list, or back
                    log("hide frames: " + twoUp_->testHideFrames(f[1].toInt() != 0));
                    continue;
                }
                if (f.size() == 8 && f[0] == "clone") {   // "clone,sx,sy,x0,y0,x1,y1,m": a clone stroke from x0,y0 to x1,y1 copying from sx,sy (m: Match tone)
                    log("clone: " + twoUp_->testClone(QPointF(f[1].toDouble(), f[2].toDouble()), QPointF(f[3].toDouble(), f[4].toDouble()),
                                                      QPointF(f[5].toDouble(), f[6].toDouble()), f[7].toInt() != 0));
                    continue;
                }
                if (f.size() == 2 && f[0] == "save") {   // "save,NAME": the retouch result written as NAME in the output folder of the test
                    log(QString("saved %1: %2").arg(f[1]).arg(twoUp_->saveResultTo(QDir(dir).filePath(f[1]))));
                    continue;
                }
                if (f.size() == 1 && f[0] == "undo") { twoUp_->testUndo(); log("undo: " + twoUp_->testState()); continue; }
                if (f.size() == 1 && f[0] == "st") { log("state: " + twoUp_->testState()); continue; }   // the retouch as it stands: a hash of the result, the strokes, the layers
                if (f.size() == 5 && f[0] == "q") {   // "q,x0,y0,x1,y1": a brush stroke, nothing saved
                    twoUp_->testStroke(QPointF(f[1].toDouble(), f[2].toDouble()), QPointF(f[3].toDouble(), f[4].toDouble()));
                    log("stroke: " + twoUp_->testState());
                    continue;
                }
                if (f.size() == 1 && f[0] == "reset") { twoUp_->testReset(); log("reset: " + twoUp_->testState()); continue; }   // (its question is answered by --auto-boxes)
                if (f.size() == 1 && f[0] == "off") { twoUp_->setRetouch(false); log("retouch off: " + twoUp_->testState()); continue; }
                if (f.size() == 1 && f[0] == "end") { QTimer::singleShot(300, this, &QWidget::close); return; }
                if (f.size() >= 2 && f[0] == "fl") { log("frame list " + f.mid(1).join(',') + ": " + testFrameList(f.mid(1))); continue; }
                if (f.size() == 1 && f[0] == "list") { log("list: " + twoUp_->testList()); continue; }   // the compare window's rows and what its panes show
                // the list's own controls: "rows,NAME,NAME" selects, "rm" removes the selected, "clear,K" is the Clear menu's
                // entry K, "sort,COLUMN,DOWN" a click on a heading (-1: as added), "side" the selected side by side,
                // "tick,NAME,1" a row's box, "back" the removed outputs again, "feed" Compare pressed again
                if (f.size() >= 2 && f[0] == "rows") { log("rows: " + twoUp_->testSelectRows(f.mid(1))); continue; }
                if (f.size() == 1 && f[0] == "rm") { const QString l = twoUp_->testRemoveSelected(); log("remove: " + l + " | " + twoUp_->statusBar()->currentMessage()); continue; }
                if (f.size() == 2 && f[0] == "clear") { const QString l = twoUp_->testClear(f[1].toInt()); log("clear: " + l + " | " + twoUp_->statusBar()->currentMessage()); continue; }
                if (f.size() == 3 && f[0] == "sort") { log("sort: " + twoUp_->testSort(f[1].toInt(), f[2].toInt() != 0)); continue; }
                if (f.size() == 1 && f[0] == "side") { log("side by side: " + twoUp_->testSideBySide()); continue; }
                if (f.size() == 3 && f[0] == "tick") { log("tick: " + twoUp_->testTick(f[1], f[2].toInt() != 0)); continue; }
                if (f.size() == 1 && f[0] == "back") { log("bring back: " + twoUp_->testBringBack()); continue; }
                if (f.size() == 1 && f[0] == "feed") { feedCompare(); log("compare again: " + twoUp_->testList()); continue; }
                // "mv,NAME[,NAME...],BEFORE" drags rows to before a row ("-": to the end), "drop,NAME,2" drops a row onto
                // that pane (1 = the left one), "key,down" an arrow key in the list (up, down, home, end, enter), "cols"
                // the headings on show with each row's pane mark and size
                if (f.size() >= 3 && f[0] == "mv") { log("move: " + twoUp_->testMoveRows(f.mid(1, f.size() - 2), f.last() == "-" ? QString() : f.last())); continue; }
                // "drag,NAME[,NAME...],OVER,1" the drag's own events in the list: dropped over that row's lower (1) or upper (0) half
                if (f.size() >= 4 && f[0] == "drag") { log("drag in the list: " + twoUp_->testDragInList(f.mid(1, f.size() - 3), f[f.size() - 2], f.last() == "1")); continue; }
                if (f.size() == 3 && f[0] == "drop") { log("drop on pane: " + twoUp_->testDropOnPane(f[1], f[2].toInt() - 1)); continue; }
                if (f.size() == 2 && f[0] == "key") {
                    const int k = f[1] == "up" ? Qt::Key_Up : f[1] == "down" ? Qt::Key_Down : f[1] == "home" ? Qt::Key_Home : f[1] == "end" ? Qt::Key_End : Qt::Key_Return;
                    log("key " + f[1] + ": " + twoUp_->testArrow(k));
                    continue;
                }
                // "pano,OUT.tif,NAME,NAME[,NAME...]": those images joined into a panorama written to OUT.tif
                if (f[0] == "panogo") { log("panorama button: " + twoUp_->testPanoramaButton(f.value(1) == "cancel")); continue; }   // Make panorama pressed, with the ticks as they are
                if (f.size() >= 4 && f[0] == "pano") { log("panorama: " + twoUp_->testPanorama(f.mid(2), f[1])); continue; }
                if (f.size() == 1 && f[0] == "geo") {   // the geometry report, short and with its details; a picture of the main window with each
                    log("geometry, short:\n" + geoBrief_);
                    for (QWidget* w = geometry_; w; w = w->parentWidget()) if (auto* dock = qobject_cast<QDockWidget*>(w)) { dock->raise(); break; }
                    QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents);
                    geoDetails_->setChecked(false);
                    this->grab().save(QDir(dir).filePath("main_short.png"));
                    geoDetails_->setChecked(true);
                    for (int i = 0; i < 5; ++i) QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents, 50);
                    log("geometry, as shown with Details:\n" + geometry_->text());
                    this->grab().save(QDir(dir).filePath("main_details.png"));
                    continue;
                }
                if (f.size() == 1 && f[0] == "cols") { log("columns: " + twoUp_->testColumns()); continue; }
                if (f.size() == 1 && f[0] == "again") {   // Render pressed again with the compare window open; its list when that render is done, then the end
                    render();
                    QTimer* again = new QTimer(this);
                    connect(again, &QTimer::timeout, this, [this, again, log] {
                        if (worker_.running()) return;
                        again->stop();
                        QTimer::singleShot(500, this, [this, log] {
                            log("after the second render: " + twoUp_->testList());
                            log("retouch: " + twoUp_->testState());
                            log("tool: " + twoUp_->testTool(1));
                            twoUp_->setRetouch(false);
                            log("list, retouch off: " + twoUp_->testList());
                            QTimer::singleShot(300, this, &QWidget::close);
                        });
                    });
                    again->start(300);
                    return;
                }
                if (f.size() == 2 && f[0] == "sel") { twoUp_->select(1, f[1]); log("select right: " + twoUp_->testActive(1)); continue; }   // "sel,NAME": NAME in the right pane, whatever the mode
                if (f.size() == 3 && f[0] == "cur") { twoUp_->testCursor(f[1].toDouble(), f[2].toDouble()); continue; }   // "cur,fx,fy": the cursor over the left pane
                if (f.size() == 2 && f[0] == "pick") { log("pick left: " + twoUp_->testPickLeft(f[1])); continue; }   // "pick,NAME": NAME picked for the left pane
                if (f.size() == 1 && f[0] == "broken") { log("stroke cut short: " + twoUp_->testBrokenStroke()); continue; }
                if (f.size() == 1 && f[0] == "savename") { log("save name: " + twoUp_->testSaveName()); continue; }   // what Save result would offer
                if (f.size() == 2 && f[0] == "clone" && f[1] == "off") { twoUp_->testCloneOff(); continue; }   // the brush paints from the other pane again
                if (f.size() == 2 && f[0] == "tool") {   // "tool,1": the Rectangle button pressed (2: Lasso), and off again
                    log("tool: " + twoUp_->testTool(f[1].toInt()));
                    continue;
                }
                if (f.size() == 1 && f[0] == "frames") {   // every frame of the stack into the list
                    log(QString("add frames: %1 rows").arg(twoUp_->testAddFrames()));
                    continue;
                }
                if (f.size() == 3 && f[0] == "h") {   // "h,x,y": Frame here at that image position
                    log("frame here: " + twoUp_->testFrameHere(f[1].toInt(), f[2].toInt()));
                    continue;
                }
                if (f.size() == 2 && f[0] == "pane") {   // "pane,3": a click in that pane (1 = the left one)
                    log("pane: " + twoUp_->testActive(f[1].toInt() - 1));
                    continue;
                }
                if (f.size() == 2 && f[0] == "r") {   // "r,NAME": NAME on the right, Retouch on (B stays on the left)
                    twoUp_->select(1, f[1]);
                    twoUp_->setRetouch(true);
                    continue;
                }
                if (f.size() == 5 && f[0] == "s") {   // "s,x0,y0,x1,y1": a brush stroke, then the result saved
                    log("stroke: " + twoUp_->testStroke(QPointF(f[1].toDouble(), f[2].toDouble()), QPointF(f[3].toDouble(), f[4].toDouble())));
                    log(QString("saved: %1").arg(twoUp_->saveResultTo(QDir(dir).filePath("B_painted.tif"))));
                    continue;
                }
                if (f.size() == 2 && f[0] == "step") {   // "step,-1": PgUp (or 1: PgDn) in the pane the list fills
                    log("step: " + twoUp_->testStep(f[1].toInt()));
                    continue;
                }
                if (f.size() == 2 && f[0] == "show") {   // "show,FILE": the main window's "Show in the compare window" for that frame
                    twoUp_->showFrame(f[1]);
                    log("show frame: " + twoUp_->statusBar()->currentMessage());
                    continue;
                }
                if (f.size() == 1 && f[0] == "grab") {   // a picture of the window as it is, then the end
                    QTimer::singleShot(1500, this, [this, grab] { grab("g1_window"); QTimer::singleShot(300, this, &QWidget::close); });
                    return;
                }
                if (f.size() == 2 && f[0] == "a") {   // "a,FILE": FILE added and shown on the right (a frame of the stack comes up lined up)
                    log("added: " + twoUp_->testSource(f[1]));
                    twoUp_->setRetouch(false);
                    continue;
                }
                if (f.size() >= 3 && f[0] == "c") {   // "c,NAME,NAME[,NAME...]": those entries ticked, Make composite pressed
                    connect(twoUp_, &CompareWindow::compositeFinished, this, [this, log, grab](bool ok) {
                        log(QString("composite finished: %1 | %2").arg(ok ? "ok" : "NOT ok", twoUp_->statusBar()->currentMessage()));
                        if (ok) log("retouched composite: " + twoUp_->testRetouchLast());
                        QTimer::singleShot(800, this, [this, grab] { grab("c1_composite"); QTimer::singleShot(300, this, &QWidget::close); });
                    }, Qt::SingleShotConnection);
                    twoUp_->testComposite(f.mid(1));
                    return;
                }
                if (f.size() == 6 && f[0] == "p") {   // "p,FILE,x0,y0,x1,y1": FILE shown on the right, Retouch, a stroke from it
                    const QPointF a(f[2].toDouble(), f[3].toDouble()), b(f[4].toDouble(), f[5].toDouble());
                    log("source: " + twoUp_->testSource(f[1], QDir(dir).filePath("aligned.png")));
                    log("stroke: " + twoUp_->testStroke(a, b));
                    grab("p1_painted");
                    log(QString("saved painted: %1").arg(twoUp_->saveResultTo(QDir(dir).filePath("B_painted.tif"))));
                    // then an image of another size on the right: the brush must paint nothing
                    twoUp_->addFile("other size", QDir(dir).filePath("p1_painted.png"));
                    twoUp_->select(1, "other size");
                    QTimer::singleShot(2500, this, [this, dir, log, grab, a, b] {
                        log("stroke 2: " + twoUp_->testStroke(a + QPointF(0, 400), b + QPointF(0, 400)));
                        grab("p2_other_size");
                        log(QString("saved after: %1").arg(twoUp_->saveResultTo(QDir(dir).filePath("B_painted2.tif"))));
                        twoUp_->setRetouch(false);
                        QTimer::singleShot(300, this, &QWidget::close);
                    });
                    return;
                }
                if (f.size() == 6 && f[0] == "d") {   // "d,mode,fx0,fy0,fx1,fy1": drawn as the mouse would, on the left pane
                    const int before = twoUp_->regionCount();
                    twoUp_->testDraw(f[1].toInt(), QPointF(f[2].toDouble(), f[3].toDouble()), QPointF(f[4].toDouble(), f[5].toDouble()));
                    n += twoUp_->regionCount() - before;
                    continue;
                }
                QPolygonF p;
                int strength = 1;
                if (f.size() == 4 || f.size() == 5) {
                    const double x0 = f[0].toDouble(), y0 = f[1].toDouble(), x1 = f[2].toDouble(), y1 = f[3].toDouble();
                    p << QPointF(x0, y0) << QPointF(x1, y0) << QPointF(x1, y1) << QPointF(x0, y1);
                    if (f.size() == 5) strength = f[4].toInt();
                } else if (f.size() >= 6) {
                    for (int i = 0; i + 1 < f.size(); i += 2) p << QPointF(f[i].toDouble(), f[i + 1].toDouble());
                    if (f.size() % 2) strength = f.last().toInt();
                }
                if (twoUp_->addRegionPx(p, strength) >= 0) ++n;
            }
            log(QString("%1 regions marked").arg(n));
            grab("1_marked");
            connect(twoUp_, &CompareWindow::refineFinished, this, [this, dir, log, grab](bool ok) {
                log(QString("refine finished: %1").arg(ok ? "ok" : "NOT ok"));
                QTimer::singleShot(800, this, [this, dir, log, grab] {
                    grab("2_refined");
                    log(QString("saved all on: %1").arg(twoUp_->saveResultTo(QDir(dir).filePath("B_refined.tif"))));
                    if (twoUp_->regionCount() > 0) {
                        twoUp_->setRegionOn(0, false);
                        log(QString("saved region 1 off: %1").arg(twoUp_->saveResultTo(QDir(dir).filePath("B_refined_1off.tif"))));
                        QTimer::singleShot(600, this, [this, grab] { grab("3_first_off"); twoUp_->setRetouch(false); QTimer::singleShot(300, this, &QWidget::close); });
                    } else QTimer::singleShot(300, this, &QWidget::close);
                });
            }, Qt::SingleShotConnection);
            twoUp_->refine();
            if (!twoUp_->refining()) { log("refine did not start"); close(); }
        });
    });
    t->start(500);
}

void MainWindow::onComparison(int index, QImage image) {
    if (index != 0 || pendingCompare_.isEmpty()) return;
    if (image.isNull()) {
        QMessageBox::warning(this, "xLamina", QString("%1 could not be read.").arg(pendingCompare_));
        statusBar()->clearMessage();
        pendingCompare_.clear();
        return;
    }
    compare_[pendingCompare_] = forDisplay(image);   // read like a frame: the stack's profile is the best guess for its colours
    pendingCompare_.clear();
    rebuildTabs();
    for (int i = 0; i < tabs_->count(); ++i) if (compare_.contains(tabs_->tabText(i))) tabs_->setCurrentIndex(i);
    showOutput(tabs_->currentIndex());
}

// the outputs of the last render, then the comparison images
void MainWindow::rebuildTabs() {
    QString cur = tabs_->currentIndex() >= 0 ? tabs_->tabText(tabs_->currentIndex()) : QString();
    tabs_->blockSignals(true);
    while (tabs_->count()) tabs_->removeTab(0);
    if (result_ && result_->rc == 0) {
        for (const auto& n : result_->result.names) tabs_->addTab(QString::fromStdString(n));
        if (developer_ && hasDepth()) {   // the depth map, with the developer controls
            int t = tabs_->addTab("depth");
            tabs_->setTabToolTip(t, "The depth map: the frame each pixel of B comes from, in the colours chosen under the tabs.");
        }
    }
    for (auto it = compare_.begin(); it != compare_.end(); ++it) {
        int t = tabs_->addTab(it.key());
        tabs_->setTabToolTip(t, "Comparison image (not an xLamina output). Close it with the middle mouse button.");
    }
    tabs_->blockSignals(false);
    for (int i = 0; i < tabs_->count(); ++i) if (tabs_->tabText(i) == cur) tabs_->setCurrentIndex(i);
}

void MainWindow::stepOutput(int delta) {
    if (tabs_->count() == 0) return;
    if (lockedFrame_ >= 0 && depthLayers()) { stepDepthFrame(delta); return; }   // a held layer: PgUp / PgDn step the layers
    int i = tabs_->currentIndex() + delta;
    if (i < 0) i = tabs_->count() - 1;
    if (i >= tabs_->count()) i = 0;
    tabs_->setCurrentIndex(i);
}

// ----------------------------------------------------------------------------- rendering

bool MainWindow::buildJob(JobOptions& jo, bool interactive) {
    jo = JobOptions();
    jo.align.dir = folder_.toStdWString();
    // the ticked frames, in list order (the list may have been reordered, and a frame may appear more than once)
    builtItems_.clear();
    for (int r = 0; r < frameList_->count(); ++r) {
        QListWidgetItem* it = frameList_->item(r);
        int idx = it->data(Qt::UserRole).toInt();
        if (idx >= 0 && it->checkState() == Qt::Checked && !it->data(kDustRowRole).toBool()) {
            builtItems_ << it;
            jo.align.paths.push_back(frames_[idx].toStdWString());
        }
    }
    jo.align.ref_rule = ref_->currentIndex() == 0 ? "middle" : ref_->currentIndex() == 1 ? "first" : "last";
    jo.align.lock_scale = lockScale_->isChecked();
    jo.stack.fix_rs = fixRs_->isChecked();
    jo.stack.fix_banding = fixBanding_->isChecked();
    if (fov_->value() > 0) jo.align.um_per_px = -fov_->value();
    jo.stack.po.g.scale = scale_->currentIndex() == 0 ? 1.0 : 0.5;
    jo.stack.po.g.interp = interp_->currentIndex();
    jo.stack.soft_cutoff = softCutoff_->value();
    jo.stack.c_smoothing = smoothing_->value();
    jo.stack.po.c_radius_px = cradius_->value();
    jo.stack.po.b_radius_px = bradius_->value();
    // the settings that name the saved files: interpolation, smoothing, C and B radii
    builtTag_ = QString("%1_s%2_c%3_b%4").arg(interp_->currentText().toLower().remove(' ')).arg(smoothing_->value(), 0, 'g', 2)
                    .arg((int)cradius_->value()).arg((int)bradius_->value());
    if (jo.stack.po.g.scale < 1.0) builtTag_ += "_half";   // a half-resolution render is not taken for the full one by its name
    if (fixRs_->isChecked()) builtTag_ += "_rs";           // the rolling-shutter corrections (FINDINGS 51) tell renders apart
    if (fixBanding_->isChecked()) builtTag_ += "_band";
    if (advanced_->isChecked()) {
        jo.stack.po.depth_fraction = depthRes_->currentData().toDouble();
        jo.stack.po.depth_two_scale = depthRes_->currentIndex() == 1;   // 1/2: the focus at two scales
        jo.stack.po.radius_px = focusRadius_->value();
        jo.stack.po.power = focusPower_->value();
        jo.stack.po.depth_fm_px = depthFmPx_->value();
        jo.stack.po.vol_agg_px = volAggPx_->value();
        jo.stack.refine_r = refineR_->value();
        jo.stack.refine_fm_px = refineFmPx_->value();
        jo.stack.b_fade = softPx_->value();
        jo.stack.glow_guard = glowGuard_->isChecked();
        jo.stack.halo_prior = haloPrior_->value();
        jo.stack.dark_prior = darkPrior_->value();
        jo.stack.dark_reach_px = darkReach_->value();
        jo.stack.po.flat_blur_px = flatBlur_->value();
        jo.stack.end_claim = endClaim_->isChecked();
    }
    // the dust map: one named in the settings is read at the first render that wants it
    if (!dust_ && !dustPath_.isEmpty() && QFileInfo::exists(dustPath_)) setDustMap(dustPath_, true);
    jo.dust = dust_;
    if (dust_) builtTag_ += "_dust";
    jo.stack.outputs = selectedOutputs();
    jo.stack.diagnostics = false;   // no depth.f32 and friends in the output folder
    jo.out = outDir_->text().isEmpty() ? std::string() : outDir_->text().toStdString();
    perfFromUi().apply(jo);
    if (interactive) {
        if (builtItems_.size() < 2) { QMessageBox::information(this, "xLamina", "A stack needs at least 2 ticked frames."); return false; }
        if (jo.stack.outputs.empty()) { QMessageBox::information(this, "xLamina", "Choose at least one output."); return false; }
    }
    return true;
}

void MainWindow::render() {
    if (folder_.isEmpty()) { chooseFolder(); if (folder_.isEmpty()) return; }
    if (worker_.running()) return;
    if (bench_ && bench_->running()) { note("The benchmark is running: stop it first.", 4000); return; }
    JobOptions jo;
    if (!buildJob(jo, true)) return;
    // the frames' folder is gone (a drive unplugged, a folder renamed): said as that. The output folder beside it
    // could not be made either, and the failure blamed the output folder.
    if (!QDir(folder_).exists()) {
        setStage("Cannot render: the folder with the frames is not there.");
        if (!batchRunning_) QMessageBox::warning(this, "xLamina", QString("The folder with the frames is not there any more:\n%1\n\nIs its drive still connected? "
                                                                          "Connect it and press Render again, or open the stack where it is now.").arg(QDir::toNativeSeparators(folder_)));
        return;
    }
    // no NVIDIA GPU, or one too old: said here in words (a batch goes on and notes the failure per folder instead)
    if (QString gp = QString::fromStdString(stackcore::gpu_problem(jo.align.devs, true)); !gp.isEmpty() && !batchRunning_) {
        setStage("Cannot render: no usable NVIDIA GPU.");
        QMessageBox::warning(this, "xLamina", gp);
        return;
    }
    // a dust map of another size than the frames corrects nothing: asked before the render, not found in the log after it
    if (jo.dust && !jo.align.paths.empty() && !batchRunning_) {
        const TiffInfo t = tiff_probe(jo.align.paths.front());
        if (t.ok() && ((int)t.width != jo.dust->w || (int)t.height != jo.dust->h)) {
            const auto a = QMessageBox::question(this, "xLamina", QString("The dust map (%1) is %2 x %3; these frames are %4 x %5.\n\nIt cannot be used on them: a dust map must be exactly the frames' size (develop it the same way as the frames, with the same crop).\n\nRender without it?")
                                                                      .arg(QString::fromStdString(jo.dust->name)).arg(jo.dust->w).arg(jo.dust->h).arg(t.width).arg(t.height),
                                                 QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Yes);
            if (a != QMessageBox::Yes) return;
            jo.dust.reset();
            builtTag_.remove("_dust");
        }
    }
    // more frames than the depth stage takes: said now, not after the alignment and the first pass
    if ((int)builtItems_.size() > stackcore::kMaxFrames && !batchRunning_) {
        QMessageBox::warning(this, "xLamina", QString("%1 frames are ticked; one render takes at most %2.\n\n"
                                                      "Untick frames (every second one, or one end of the stack) and render again.")
                                                  .arg(builtItems_.size()).arg(stackcore::kMaxFrames));
        return;
    }
    const QString placed = placeOutputs(jo, outDir_->text().isEmpty() ? folder_ + "_stacker" : outDir_->text());
    jobItems_ = builtItems_;   // the render starts: its rows and its file tag
    jobTag_ = builtTag_;
    if (!jo.stack.cache_frames) worker_.releaseCache();
    thumbs_.stop();   // resumed in onFinished
    cache_.clear();
    // the compare window lets the last render go too, so that its memory is this render's to use: an open one keeps
    // the pictures of its outputs to compare with the new ones, a closed one forgets them
    if (twoUp_) { if (twoUp_->isVisible()) twoUp_->releaseRender(); else twoUp_->closeForNewStack(); }
    result_.reset();
    rebuildTabs();
    log_->clear();
    liveView_->hide();
    saveSettings();
    logRunStart("render", jo);
    setBusy(true);
    if (!placed.isEmpty()) note(placed, 15000);
    stageText_ = "starting";
    elapsed_.start();
    tick_.start();
    if (hwDock_) hwDock_->raise();   // the hardware panel to the front for the run
    liveItem_ = markedItem_ = nullptr;
    lastLiveFrame_ = -1;
    lastView_.invalidate();
    listTick_.start();
    int live = liveRes_->currentData().toInt();
    prepareLiveView();
    worker_.start(jo, live > 0 ? live : 12, live == 0);
}

// Check frames: the ticked frames aligned and nothing else. The list gets its lines and colours (shift, sharpness,
// warp) and the Drop actions their frames, as after a render; the last render and its outputs stay as they are. The
// worker keeps what the alignment measured, so the Render that follows measures only what the dropped frames changed.
void MainWindow::checkFrames() {
    if (folder_.isEmpty()) { chooseFolder(); if (folder_.isEmpty()) return; }
    if (worker_.running() || batchRunning_) return;
    if (bench_ && bench_->running()) { note("The benchmark is running: stop it first.", 4000); return; }
    JobOptions jo;
    if (!buildJob(jo, false)) return;
    if (builtItems_.size() < 2) { QMessageBox::information(this, "xLamina", "A stack needs at least 2 ticked frames."); return; }
    if (!QDir(folder_).exists()) {
        setStage("Cannot check: the folder with the frames is not there.");
        QMessageBox::warning(this, "xLamina", QString("The folder with the frames is not there any more:\n%1\n\nIs its drive still connected?").arg(QDir::toNativeSeparators(folder_)));
        return;
    }
    if (QString gp = QString::fromStdString(stackcore::gpu_problem(jo.align.devs, true)); !gp.isEmpty()) {
        setStage("Cannot check: no usable NVIDIA GPU.");
        QMessageBox::warning(this, "xLamina", gp);
        return;
    }
    if (result_ && result_->rc == 0) jo.align.cache_also = result_->align.paths;   // the last render's frames stay in memory (Refine, Frame here)
    checkRun_ = builtItems_;   // (checkItems_ and check_ stay the last finished check's: this one may be cancelled)
    checking_ = true;
    if (!jo.stack.cache_frames) worker_.releaseCache();
    thumbs_.stop();   // resumed in onFinished
    saveSettings();
    logRunStart("check", jo);
    setBusy(true);
    stageText_ = "starting";
    elapsed_.start();
    tick_.start();
    if (hwDock_) hwDock_->raise();
    worker_.startCheck(jo);
}

// ----------------------------------------------------------------------------- the dust map

void MainWindow::chooseDustMap() {
    if (worker_.running()) { note(busyWhat() + "; set the dust map when it has finished.", 4000); return; }
    const QString start = !dustPath_.isEmpty() ? QFileInfo(dustPath_).absolutePath() : folder_.isEmpty() ? recent_.value(0) : folder_;
    const QString fn = QFileDialog::getOpenFileName(this, "Dust map: a photograph of an evenly lit white background", start,
                                                    QString("Images (*.tif *.tiff *.jpg *.jpeg *.png);;Images and raw files (*.tif *.tiff *.jpg *.jpeg *.png %1);;All files (*)").arg(kRawPatterns));
    if (fn.isEmpty()) return;
    // a raw file is the whole sensor; frames developed from raw are usually cropped a little, and a map of another
    // size cannot be used: said before the choice is made, not at the first render
    if (isRawFile(fn)) {
        const auto a = QMessageBox::question(this, "xLamina",
            QString("%1 is a raw file.\n\nxLamina can read it if Windows can (the Raw Image Extension), but a raw file is the whole sensor, and frames "
                    "developed from raw are usually a little smaller. A dust map must be exactly the frames' size.\n\n"
                    "The sure way: develop this file the same way as the frames (same program, same crop) and choose that TIFF or JPEG.\n\nTry the raw file anyway?")
                .arg(QFileInfo(fn).fileName()), QMessageBox::Yes | QMessageBox::Cancel, QMessageBox::Cancel);
        if (a != QMessageBox::Yes) return;
    }
    setDustMap(fn, false);
}

// The dust map in use: read and searched for dust now (a second or two for a 45 Mpx frame), kept for every render
// until it is dropped, and remembered between sessions by its path (read again at the first render then).
// An empty path drops it. quiet: no boxes (the path from the settings).
bool MainWindow::setDustMap(const QString& path, bool quiet) {
    auto show = [this] {
        syncDustRow();   // the map's own row in the list, when it is a file of the open folder
        dustClear_->setEnabled(!dustPath_.isEmpty());
        dustAdjust_->setEnabled(!dustPath_.isEmpty());
        if (dustPath_.isEmpty()) { dustLabel_->setText("none"); return; }
        const QString name = QFileInfo(dustPath_).fileName();
        dustLabel_->setText(dust_ ? QString("%1 (%2 spot%3)").arg(name).arg(dust_->spots).arg(dust_->spots == 1 ? "" : "s") : name);
    };
    if (path.isEmpty()) {
        dust_.reset();
        dustPath_.clear();
        show();
        if (!quiet) note("The dust map is no longer used.", 5000);
        return true;
    }
    std::shared_ptr<const stackcore::DustFix> fix;
    if (quiet) {   // the map named in the settings, with the settings it was accepted with
        QApplication::setOverrideCursor(Qt::WaitCursor);
        auto f = std::make_shared<stackcore::DustFix>();
        std::string why;
        const bool ok = stackcore::build_dust_fix(path.toStdWString(), *f, &why, dustDarker_, dustMargin_);
        QApplication::restoreOverrideCursor();
        if (!ok) {
            // said where it is seen, and the map let go: left named, every render read it again and went ahead without it
            DiagLog::write("dust map refused: " + QString::fromStdString(why));
            const QString name = QFileInfo(path).fileName();
            dust_.reset();
            dustPath_.clear();
            show();
            dustLabel_->setText(QString("none (%1 could not be used)").arg(name));
            dustLabel_->setToolTip(QString::fromStdString(why));
            note(QString("The dust map %1 is not used: %2").arg(name, QString::fromStdString(why)), 15000);
            return false;
        }
        fix = f;
    } else {       // the window that shows what is found, with its two settings
        DustDialog dlg(path, dustDarker_, dustMargin_, this);
        if (!dlg.loaded()) {
            DiagLog::write("dust map refused: " + dlg.error());
            QMessageBox::warning(this, "xLamina", QString("%1\n\n%2").arg(QDir::toNativeSeparators(path), dlg.error()));
            show();
            return false;
        }
        if (dlg.exec() != QDialog::Accepted || !dlg.fix()) { show(); return false; }
        fix = dlg.fix();
        dustDarker_ = dlg.darker();
        dustMargin_ = dlg.margin();
    }
    dust_ = fix;
    dustPath_ = path;
    show();
    DiagLog::write(QString("dust map %1: %2 x %3, %4 spots, %5 pixels in and around them (darker by %6 %, margin %7 px)")
                       .arg(QFileInfo(path).fileName()).arg(fix->w).arg(fix->h).arg(fix->spots).arg(fix->px.size()).arg(100.0 * fix->darker, 0, 'f', 1).arg(fix->margin));
    if (!quiet) note(QString("Dust map set: %1 spot%2. They are taken out of every frame of %3 x %4 from now on.")
                                             .arg(fix->spots).arg(fix->spots == 1 ? "" : "s").arg(fix->w).arg(fix->h), 8000);
    return true;
}
// A run's block in the session's log (diaglog.h): what is rendered and under which settings, so a log sent by
// someone else says what their render was. The folder by its name only.
void MainWindow::logRunStart(const QString& what, const stackcore::JobOptions& jo) {
    // where the frames, the outputs and the dust map are stays out of the log: the engine's lines carry whole paths
    DiagLog::hideFolder(QFileInfo(folder_).absolutePath());
    if (!jo.out.empty()) DiagLog::hideFolder(QFileInfo(QString::fromStdString(jo.out)).absolutePath());
    if (!dustPath_.isEmpty()) DiagLog::hideFolder(QFileInfo(dustPath_).absolutePath());
    QStringList l;
    const QString first = jo.align.paths.empty() ? QString() : QString::fromStdWString(jo.align.paths.front().wstring());
    TiffInfo info = first.isEmpty() ? TiffInfo() : tiff_probe(first.toStdWString());
    jobFrameW_ = first.isEmpty() ? 0 : (int)info.width;   // (for the live view's scale bar)
    jobScale_ = jo.stack.po.g.scale > 0 ? jo.stack.po.g.scale : 1.0;
    qint64 bytes = 0;
    for (const auto& p : jo.align.paths) bytes += QFileInfo(QString::fromStdWString(p.wstring())).size();
    l << QString("folder \"%1\": %2 frames, %3 x %4, %5-bit, %6 sample%7, %8, %9 GB on disk")
             .arg(QFileInfo(folder_).fileName()).arg(jo.align.paths.size()).arg(info.width).arg(info.height).arg(info.bits).arg(info.samples)
             .arg(info.samples == 1 ? "" : "s", info.jpeg ? "JPEG" : info.wic ? "compressed TIFF" : "TIFF").arg(bytes / 1e9, 0, 'f', 1);
    QStringList outs;
    for (const auto& o : jo.stack.outputs) outs << QString::fromStdString(o);
    l << QString("outputs %1; scale %2; reference %3; lock scale %4; interpolation %5; smoothing %6; C radius %7; B radius %8; FOV %9 mm")
             .arg(outs.join(',')).arg(jo.stack.po.g.scale).arg(QString::fromStdString(jo.align.ref_rule)).arg(jo.align.lock_scale)
             .arg(interp_->currentText()).arg(jo.stack.c_smoothing).arg(jo.stack.po.c_radius_px).arg(jo.stack.po.b_radius_px).arg(fov_->value());
    l << QString("rolling-shutter fix %1; banding fix %2; depth resolution %3; advanced %4; live view 1/%5")
             .arg(jo.stack.fix_rs).arg(jo.stack.fix_banding).arg(QString::number(jo.stack.po.depth_fraction) + (jo.stack.po.depth_two_scale ? " at two scales" : "")).arg(advanced_->isChecked()).arg(liveRes_->currentData().toInt());
    l << (jo.dust ? QString("dust map %1: %2 x %3, %4 spots").arg(QString::fromStdString(jo.dust->name)).arg(jo.dust->w).arg(jo.dust->h).arg(jo.dust->spots) : QString("no dust map"));
    l << perfFromUi().summary();
    l << "now: " + hostSummary();
    DiagLog::runStart(what, l);
}

// What a failed job tells the user: what happened, in words, and what to do next. The engine's cause when it noted
// one (pipeline.h Fail), else the return code, else the first error line of the log.
QString MainWindow::failureMessage(const JobResultData& d) const {
    using stackcore::Fail;
    const QString during = d.stage.isEmpty() ? QString() : QString(" during \"%1\"").arg(d.stage);
    const QString detail = QString::fromStdString(d.fail.detail);
    Fail kind = d.fail.kind;
    if (d.rc == 4 && kind != Fail::HostMemory) kind = Fail::None;   // the cards' memory, said below
    switch (kind) {
    case Fail::HostMemory:
        if (detail.startsWith("The alignment of"))   // refused before it began, with the figures
            return detail + QString("\n\nUntick frames, close other programs, or untick \"Keep the frames resident in host memory\" in "
                                    "File > Preferences > Performance.");
        return QString("This PC ran out of memory (RAM)%1.\n\nClose other programs, untick \"Keep the frames resident in host memory\" in "
                       "File > Preferences > Performance, or render fewer frames. Half resolution (Output) needs a quarter of the memory.").arg(during);
    case Fail::GpuFault:
        // a driver older than the build's GPU code ("the provided PTX was compiled with an unsupported toolchain"), or the
        // start-of-render check's own sentence
        if (detail.contains("PTX") || detail.contains("toolchain") || detail.contains("JIT"))
            return QString("The NVIDIA driver on this PC is too old for xLamina.\n\nInstall the current driver (nvidia.com/drivers, or the NVIDIA app), then start xLamina again.");
        if (detail.startsWith("The NVIDIA driver") || detail.startsWith("The graphics card") || detail.startsWith("xLamina needs")) return detail;
        return QString("The graphics driver stopped responding%1 (%2).\n\nClose xLamina and open it again before the next render. "
                       "If it happens again, update the NVIDIA driver.").arg(during, detail);
    case Fail::FileRead:
        return QString("A frame could not be read%1:\n%2\n\nCheck that the drive is still connected and the file opens elsewhere, "
                       "or untick that frame and %3 again.").arg(during, detail, QString(d.check ? "check" : "render"));
    case Fail::FileWrite:
        return QString("The result could not be written:\n%1\n\nChoose another Output folder (or free some space, or close the program "
                       "that has the file open) and render again.").arg(QDir::toNativeSeparators(detail));
    case Fail::Alignment:
        return QString("The frames could not be aligned: %1.\n\nIf one frame is unlike the others (another subject, a blank or badly "
                       "blurred frame), untick it and %2 again.").arg(detail, QString(d.check ? "check" : "render"));
    case Fail::FramesUnusable:
        return QString("%1 of the ticked frames cannot be stacked:\n%2").arg(d.align.rejected.size()).arg(detail);
    case Fail::TooManyFrames:
        return QString("The stack has %1 frames; one render takes at most %2.\n\nUntick frames (every second one, or one end of the "
                       "stack) and render again.").arg(detail).arg(stackcore::kMaxFrames);
    default: break;
    }
    if (d.rc == 4) {
        // before the fusion (reading the frames, the alignment) there are no strips and no depth resolution to fall
        // back to, and the advice is another: fewer things on the card at once
        const bool early = d.stage.startsWith("reading") || d.stage.startsWith("frames from") || d.stage.startsWith("align") || d.align.T.empty();
        if (early && !d.sweep && !d.regions && !d.composite)
            return QString("The graphics card ran out of memory%1, before the stacking began.\n\nClose other programs that use the GPU. If it happens "
                           "again, lower \"Pairs in flight\" and \"Streams per GPU\" in File > Preferences > Performance.").arg(during);
        return QString("The graphics card ran out of memory%1, even in strips and at a lower depth resolution.\n\nClose other programs "
                       "that use the GPU, set Output to Half resolution, or untick outputs you do not need.").arg(during);
    }
    if (d.rc == 2) return QString("A setting was not accepted%1: %2").arg(during, d.error.isEmpty() ? "see the Log panel" : d.error);
    return QString(d.check ? "The check failed%1.\n\n%2\n\nHelp > Report a problem saves the details in one file to send."
                           : "The render failed%1.\n\n%2\n\nHelp > Report a problem saves the details in one file to send.")
        .arg(during, d.error.isEmpty() ? "The Log panel has the details." : d.error);
}

void MainWindow::cancel() {
    if (!worker_.running() || (bench_ && bench_->running())) return;
    worker_.cancel();
    cancelling_ = true;
    setStage(stageLine());
}

QString MainWindow::stageLine() const {
    QString s = QString("%1 — %2 s").arg(stageText_).arg(elapsed_.elapsed() / 1000.0, 0, 'f', 1);
    if (cancelling_) s = "Cancelling after the current frames… (" + s + ")";
    if (!jobNotice_.isEmpty()) s += "  ·  " + jobNotice_;
    return s;
}

void MainWindow::note(const QString& text, int ms) {
    noteMs_ = std::min(ms, 5000);   // long enough to be read; the message itself stays for its own time unless something follows
    noteClock_.start();
    statusBar()->showMessage(text, ms);
}

QString MainWindow::fallbackWords(const stackcore::StackOptions::Result& R) {
    QStringList l;
    if (R.strips_used > 1) l << QString("in %1 strips").arg(R.strips_used);
    if (R.depth_quarter) l << "at depth resolution 1/4";
    if (R.no_rim_check) l << "without the fine focus's rim check";
    return l.join(", ");
}

QString MainWindow::fallbackTag(const stackcore::StackOptions::Result& R) {
    QString t;
    if (R.strips_used > 1) t += QString("_%1strips").arg(R.strips_used);
    if (R.depth_quarter) t += "_depth4";
    if (R.no_rim_check) t += "_norim";
    return t;
}

void MainWindow::setBusy(bool busy) {
    if (!busy) { cancelling_ = false; jobNotice_.clear(); }
    renderBtn_->setEnabled(!busy);
    renderAct_->setEnabled(!busy);
    cancelBtn_->setEnabled(busy);
    cancelAct_->setEnabled(busy);
    if (checkAct_) checkAct_->setEnabled(!busy);
    bool canSave = !busy && ((result_ && !result_->result.names.empty()) || !compare_.isEmpty());
    saveBtn_->setEnabled(canSave);
    saveAct_->setEnabled(canSave);
    openOutAct_->setEnabled(!busy && result_ && result_->rc == 0);
    // the list stays enabled (a disabled list greys the thumbnails); showFrame ignores clicks while rendering
    progress_->setValue(0);
}

void MainWindow::onProgress(QString stage, double fraction) {
    if (bench_ && bench_->running()) {   // the benchmark's runs: only the bar
        progress_->setValue((int)std::lround(std::clamp(fraction, 0.0, 1.0) * 1000));
        return;
    }
    stageText_ = stage;
    setStage(stageLine());
    progress_->setValue((int)std::lround(std::clamp(fraction, 0.0, 1.0) * 1000));
    // the frame count comes from here, not from the live view: the view is throttled and skips frames, so its
    // last frame index stalled short of the total ("194 of 200"). Every progress call is delivered.
    // a render in strips names its stages "strip 2 of 3: pass 1: fold": the strip goes in front of the status
    QString strip;
    if (stage.startsWith("strip ")) {
        const int c = stage.indexOf(": ");
        if (c > 0) { strip = "Strip" + stage.mid(5, c - 3); stage = stage.mid(c + 2); }
    }
    if (stage.startsWith("reading") || stage.startsWith("frames from") || stage.startsWith("pass")) {
        const int total = checking_ ? checkRun_.size() : jobItems_.size();
        const int n = (int)std::lround(std::clamp(fraction, 0.0, 1.0) * total);
        // "frames from memory": the stack was read while the thumbnails loaded; this pass only converts it for the alignment
        const QString what = stage.startsWith("reading") ? "Read" : stage.startsWith("frames from") ? "From memory"
                           : stage.startsWith("pass 1") ? "Aligned" : stage.startsWith("pass 2") ? "Fine-focused" : "Composed";
        progressStatus_ = QString("%1 %2 of %3 frames").arg(what).arg(n).arg(total);
    } else if (!stage.isEmpty()) {   // "aligning pairs" (a share of the pairs), "depth map", "finalize", "done"
        progressStatus_ = stage;
        progressStatus_[0] = progressStatus_[0].toUpper();
        if (fraction > 0.0 && fraction < 1.0) progressStatus_ += QString(" — %1 %").arg((int)std::lround(fraction * 100));
    }
    if (!strip.isEmpty()) progressStatus_ = strip + progressStatus_;
    if (!noteHeld()) statusBar()->showMessage(progressStatus_);
}

// a building map or an output preview, already 8-bit and in sRGB (the LivePlayer converts them on its thread)
void MainWindow::onPreview(QString name, QImage image) {
    if (image.isNull() || (bench_ && bench_->running())) return;
    if (name.endsWith("(building)") || name.startsWith("depth map")) {   // the right pane: what the render is building
        if (liveView_->isHidden()) {
            liveView_->show();
            int half = split_->width() / 2;
            split_->setSizes({half, half});
            view_->fit();
        }
        liveView_->setImage(image, true);
        applyViewScale();
        liveView_->setToolTip(name);
        liveView_->setLabel(name);
        return;
    }
    current_ = name;
    paneLive_ = true;
    depthBar_->hide();
    view_->setImage(image, true);
    setViewScale(outFovFrac_);
    view_->setLabel(name + "  (preview)");
    statusBar()->showMessage(QString("Preview: %1").arg(name));
}

// the stage text is drawn inside the progress bar; the hidden label keeps the plain text
void MainWindow::setStage(const QString& text) {
    stage_->setText(text);
    progress_->setFormat(QString(text).replace('%', "%%"));   // a literal % in the text, not a QProgressBar field
}

void MainWindow::onLog(QString line) {
    log_->appendPlainText(line);
    // developer aid: XLAMINA_LOG=C:\x\gui.log mirrors the Log tab to a file (unattended runs)
    static const QString path = testEnv("XLAMINA_LOG");
    if (!path.isEmpty()) {
        QFile f(path);
        if (f.open(QIODevice::Append | QIODevice::Text)) { f.write(line.toUtf8()); f.write("\n"); }
    }
}

void MainWindow::setStatusGeometry(const JobResultData& d) {
    const auto& A = d.align;
    int cw = A.rect[2] - A.rect[0] + 1, ch = A.rect[3] - A.rect[1] + 1;
    // the size is the outputs' own (half the crop's at Half resolution, up to 3 px less after a render in strips);
    // the reference by its file and its place counted from 1, as the list shows the frames
    const bool sized = d.result.w > 0 && d.result.h > 0;
    const int ow = sized ? d.result.w : cw, oh = sized ? d.result.h : ch;
    const QString refName = A.ref >= 0 && A.ref < (int)A.paths.size() ? QString::fromStdWString(A.paths[A.ref].filename().wstring()) : QString("?");
    const auto& R = d.result;
    // The short report: what was stacked, its scale, the frames to look at, the time and the place. The rest (how
    // the alignment went, the figures behind each flag, where the time went) is under Details.
    QString g = QString("%1 frames, %2 × %3 → %4 × %5%10 (crop L%6 R%7 T%8 B%9)")
                    .arg(A.paths.size()).arg(A.W).arg(A.H).arg(ow).arg(oh).arg(A.rect[0]).arg(A.W - 1 - A.rect[2]).arg(A.rect[1])
                    .arg(A.H - 1 - A.rect[3]).arg(sized && ow < cw - 3 ? " at half resolution" : "");
    if (const QString gaveUp = fallbackWords(d.result); !gaveUp.isEmpty()) g += QString("\nGPU memory was short: rendered %1").arg(gaveUp);
    const double spread = 100 * (A.smax / A.smin - 1);
    const double upp = fov_->value() > 0 ? fov_->value() * 1000.0 / A.W : 0;
    if (upp > 0)
        g += QString("\n%1 µm/px, output FOV %2 × %3 mm; scale spread %4 %")
                 .arg(upp, 0, 'f', 4).arg(cw * upp / 1000, 0, 'f', 3).arg(ch * upp / 1000, 0, 'f', 3).arg(spread, 0, 'f', 2);
    else g += QString("\nScale spread %1 % (set Field of view for µm/px)").arg(spread, 0, 'f', 2);
    {
        QStringList flags;
        if (!shifted_.isEmpty()) flags << QString("%1 shifted").arg(shifted_.size());
        if (!soft_.isEmpty()) flags << QString("%1 soft").arg(soft_.size());
        if (!warped_.isEmpty()) flags << QString("%1 warped").arg(warped_.size());
        g += flags.isEmpty() ? QString("\nNo frames flagged") : QString("\nFrames flagged: %1 (coloured in the list; the Render menu unticks them)").arg(flags.join(", "));
    }
    g += QString("\nRendered in %1 s, into %2").arg(A.seconds + R.seconds, 0, 'f', 1).arg(QDir::toNativeSeparators(d.outDir));
    QString more = QString("reference %1 (frame %2); %3/%4 pairs used, %5 outliers, NCC median %6")
                       .arg(refName).arg(A.ref + 1).arg(A.G.pairs_used).arg(A.G.pairs_total).arg(A.G.outliers).arg(A.G.ncc_median, 0, 'f', 4);
    if (upp > 0)
        more += QString("\n%1 µm/px at the reference depth, %2–%3 µm/px over the stack depth")
                    .arg(upp, 0, 'f', 5).arg(upp * A.smin, 0, 'f', 5).arg(upp * A.smax, 0, 'f', 5);
    if (!wobble_.isEmpty()) more += "\n" + QString(wobble_).replace("; ", "\n");   // (a line for each: wobble, sharpness, rolling shutter, banding)
    more += QString("\nalignment %1 s, fusion %2 s (pass 1 %3, depth %4, refine %5, compose %6, finalize %7, write %8), %9 frames/s in pass 1; %10")
                .arg(A.seconds, 0, 'f', 1).arg(R.seconds, 0, 'f', 1).arg(R.pass1_seconds, 0, 'f', 1).arg(R.depth_seconds, 0, 'f', 1)
                .arg(R.refine_seconds, 0, 'f', 1).arg(R.compose_seconds, 0, 'f', 1).arg(R.finalize_seconds, 0, 'f', 1).arg(R.write_seconds, 0, 'f', 1)
                .arg(R.frames_per_second, 0, 'f', 0).arg(perfFromUi().summary());
    more += "\nreport.json in the output folder has every frame's figures";
    geoBrief_ = g;
    geoFull_ = g + "\n" + more;
    showGeometry();
}

// the report as the Details button has it: short, or with the figures behind it
void MainWindow::showGeometry() {
    const bool details = geoDetails_ && geoDetails_->isChecked();
    geometry_->setText(geoBrief_.isEmpty() ? QString("—") : details ? geoFull_ : geoBrief_);
    // (a label that wraps does not ask its panel for the height its lines need)
    geometry_->setMinimumHeight(geometry_->heightForWidth(std::max(300, geometry_->width())));
    if (geoDetails_) {
        geoDetails_->setEnabled(!geoBrief_.isEmpty());
        geoDetails_->setText(details ? "Less" : "Details");
    }
}

// Per-frame wobble: each frame's shift (and scale, rotation) relative to the previous
// frame, from the alignment. Steps far from the median are flagged as outliers.
// Per-frame sharpness (FINDINGS 49): pass 1's focus energy against the four nearest frames' (frame_sharpness);
// a frame blurred during its exposure is flagged soft. Render > Drop shifted frames / Drop soft frames untick each kind.
void MainWindow::labelWobble(const stackcore::AlignOut& A, const stackcore::StackOptions::Result* R, const QList<QListWidgetItem*>* rows) {
    const QList<QListWidgetItem*>& items = rows ? *rows : jobItems_;
    shifted_.clear();
    soft_.clear();
    warped_.clear();
    // (a job that ended before its alignment leaves no flags: the three Drop actions stayed enabled on empty lists)
    dropShifted_->setEnabled(false);
    dropSoft_->setEnabled(false);
    dropWarped_->setEnabled(false);
    int n = (int)A.T.size();
    if (n != items.size() || n < 2) return;
    stackcore::FrameSharpness sharp;
    if (R && (int)R->frame_energy.size() == n) sharp = stackcore::frame_sharpness(R->frame_energy, softCutoff_->value());
    // a check, or a render that ended before its fusion (cancelled, failed): the frames as the alignment read them
    else if ((int)A.sharp.size() == n) sharp = stackcore::frame_sharpness(A.sharp, softCutoff_->value());
    const bool haveSharp = sharp.threshold > 0;
    const bool haveRs = A.rs_bands > 0 && (int)A.rs_px.size() == n, haveBand = (int)A.band_pct.size() == n;
    QVector<double> step(n, 0.0), sstep(n, 0.0), dx(n, 0.0), dy(n, 0.0);
    for (int k = 1; k < n; ++k) {
        const Similarity &a = A.T[k - 1], &b = A.T[k];
        dx[k] = b.tx - a.tx;
        dy[k] = b.ty - a.ty;
        step[k] = std::hypot(dx[k], dy[k]);
        double sa = std::hypot(a.zr, a.zi), sb = std::hypot(b.zr, b.zi);
        sstep[k] = 100.0 * (sb / sa - 1);
    }
    // gap[k]: how many frames of the list the step to frame k spans: 1 + the frame rows between it and the job's frame
    // before it (unticked by hand or by the Drop buttons) + the removed rows that sat between the two in the folder.
    // The stack's drift from frame to frame adds up across a gap, so a step is judged against that many frames of it.
    // jump[k]: the jumps the flagged frames in that gap carried when they were last measured (kJumpRole). Where the
    // stage moved at one of them and stayed, the step across the gap still holds that move, and frame k is not the
    // one that jumped. (Without it a stage bumped once flagged the next frame after every drop, down the stack.)
    QVector<int> gap(n, 1);
    QVector<QPointF> jump(n);
    QVector<char> hasJump(n, 0);
    for (int k = 1; k < n; ++k) {
        auto between = [&](QListWidgetItem* o) {
            ++gap[k];
            if (const QVariant j = o->data(kJumpRole); j.isValid()) { jump[k] += j.toPointF(); hasJump[k] = 1; }
        };
        const int ra = frameList_->row(items[k - 1]), rb = frameList_->row(items[k]);
        if (ra >= 0 && rb > ra)
            for (int r = ra + 1; r < rb; ++r) {
                QListWidgetItem* o = frameList_->item(r);
                if (o->data(Qt::UserRole).toInt() >= 0 && !o->data(kDustRowRole).toBool()) between(o);
            }
        const int ia = items[k - 1]->data(Qt::UserRole).toInt(), ib = items[k]->data(Qt::UserRole).toInt();
        for (QListWidgetItem* o : parked_)   // (either way round: the list may be sorted backwards)
            if (const int i = o->data(Qt::UserRole).toInt(); i > std::min(ia, ib) && i < std::max(ia, ib)) between(o);
    }
    // The shift flag (frame_flags.h): each step against the stack's usual one across its gap. A step over the limit
    // is not flagged when it is the jump a dropped frame carried (cleared 1), or the way back of the frame before,
    // which jumped and is the one flagged (cleared 2: both rows were red before, and Drop shifted took the good one).
    std::vector<stackcore::ShiftStep> ss(n);
    for (int k = 1; k < n; ++k) ss[k] = {dx[k], dy[k], gap[k], hasJump[k] != 0, jump[k].x(), jump[k].y()};
    const stackcore::ShiftFlags sf = stackcore::shift_flags(ss);
    const std::vector<char>&shifted = sf.shifted, &cleared = sf.cleared;
    const std::vector<double>& off = sf.off;
    const double med = sf.median_step;
    auto limit = [&](int k) { return sf.limit(k); };
    // a flagged row keeps how far its step lay from the drift, for the check that follows when it has been dropped
    for (int k = 0; k < n; ++k) items[k]->setData(kJumpRole, shifted[k] ? QVariant(QPointF(sf.rx[k], sf.ry[k])) : QVariant());
    // the warped outliers (FINDINGS 51): the band-to-band displacement far above the stack's, the same robust rule,
    // at least 2 px above the median (the 8-band correction is too coarse for a frame shaken that hard)
    double warpThr = 0;
    if (haveRs) {
        QVector<double> wv(A.rs_px.begin(), A.rs_px.end());
        std::sort(wv.begin(), wv.end());
        double wmed = wv[wv.size() / 2];
        QVector<double> wdev;
        for (double x : wv) wdev << std::abs(x - wmed);
        std::sort(wdev.begin(), wdev.end());
        warpThr = wmed + std::max(4 * 1.4826 * wdev[wdev.size() / 2], 2.0);
    }
    double worst = 0;
    int worstk = -1;
    int nWobble = 0, softest = -1, nWarped = 0;
    for (int k = 0; k < n; ++k) {
        QListWidgetItem* it = items[k];
        QString name = QFileInfo(frames_[it->data(Qt::UserRole).toInt()]).fileName();
        // the sharpness: the ratio to the neighbours (1.00 = as expected), shown on every row that has one
        QString sharpTxt;
        const bool hasRatio = haveSharp && sharp.ratio[k] > 0;
        const bool soft = hasRatio && sharp.soft[k];
        if (hasRatio) sharpTxt = QString("  sharp %1").arg(sharp.ratio[k], 0, 'f', 2);
        // the rolling shutter's two marks (FINDINGS 51): the frame's band-to-band displacement and its flicker banding
        QString rsTxt;
        if (haveRs) rsTxt += QString("warp %1 px").arg(A.rs_px[k], 0, 'f', 1);
        if (haveBand) rsTxt += QString("%1band %2 %").arg(rsTxt.isEmpty() ? "" : "  ").arg(A.band_pct[k], 0, 'f', 1);
        if (!rsTxt.isEmpty()) rsTxt = "\n" + rsTxt;
        if (k == 0) {
            it->setText(name + "\nfirst frame" + sharpTxt + rsTxt);
        } else {
            it->setText(QString("%1\nΔ %2 px  %3 %%4%5").arg(name).arg(step[k], 0, 'f', 2).arg(sstep[k], 0, 'f', 3).arg(sharpTxt).arg(rsTxt));
        }
        bool flag = shifted[k] != 0;
        const bool warped = haveRs && A.rs_px[k] > warpThr;
        // red = the position jumped (wobble), amber = blurred (soft), violet = warped (rolling shutter); the first that applies
        it->setForeground(flag ? QBrush(kShiftedColor) : soft ? QBrush(kSoftColor) : warped ? QBrush(kWarpedColor) : QBrush());
        // the popup: the name and its flags, then the row's numbers in the row's order, each with what it is and its
        // limit; a flagged number in its flag's colour, with one sentence on what the flag means
        auto mark = [](const QColor& c, const QString& t) { return QString("<span style='color:%1; font-weight:600'>%2</span>").arg(c.name(), t); };
        auto line = [&mark](const QString& what, const QString& value, const QString& limit, const QColor* c) {
            return QString("<tr><td>%1&nbsp;&nbsp;&nbsp;</td><td align='right'>%2&nbsp;&nbsp;&nbsp;</td><td><span style='color:gray'>%3</span></td></tr>")
                .arg(what, c ? mark(*c, value) : value, limit);
        };
        QStringList marks, why;
        if (flag) { marks << mark(kShiftedColor, "shifted"); why << "Shifted: it jumped sideways more than the stack's frames usually step."; }
        if (soft) { marks << mark(kSoftColor, "soft"); why << "Soft: blurrier than the frames around it (movement during the exposure)."; }
        if (warped) { marks << mark(kWarpedColor, "warped"); why << "Warped: shaken while the sensor was read out, so the picture is bent."; }
        QString tip = QString("<qt><div style='white-space:nowrap'><b>%1</b>&nbsp;&nbsp;%2<table cellspacing='0' cellpadding='1'>")
                          .arg(name.toHtmlEscaped(), marks.isEmpty() ? QString("<span style='color:gray'>not flagged</span>") : marks.join(", "));
        if (k == 0) tip += line("First frame of the stack", "", "", nullptr);
        else {
            // (across dropped frames the step and its limit are those of the whole gap)
            const QString from = gap[k] > 1 ? QString("the last ticked frame, %1 back").arg(gap[k]) : QString("the frame before");
            const QString offTxt = QString("%1 px off the stack's usual step").arg(off[k], 0, 'f', 2);
            const QString shiftNote = flag ? offTxt + QString(", over the limit of %1 px").arg(limit(k), 0, 'f', 2)
                                    : cleared[k] == 1 ? QString("the stage moved at a dropped frame before it")
                                    : cleared[k] == 2 ? QString("the way back from the frame before")
                                    : cleared[k] == 3 ? QString("it did not move from the frame before")
                                    : offTxt + QString(", limit %1 px").arg(limit(k), 0, 'f', 2);
            tip += line("Shift from " + from, QString("%1 px").arg(step[k], 0, 'f', 2), shiftNote, flag ? &kShiftedColor : nullptr);
            tip += line("Size change from " + from, QString("%1 %").arg(sstep[k], 0, 'f', 3), "", nullptr);
        }
        if (hasRatio)
            tip += line("Sharpness against its neighbours", QString::number(sharp.ratio[k], 'f', 2),
                        QString(soft ? "under the limit of %1" : "soft under %1").arg(sharp.threshold, 0, 'f', 2), soft ? &kSoftColor : nullptr);
        if (haveRs)
            tip += line("Warp (shake during the readout)", QString("%1 px").arg(A.rs_px[k], 0, 'f', 1),
                        QString(warped ? "over the limit of %1 px" : "limit %1 px").arg(warpThr, 0, 'f', 1), warped ? &kWarpedColor : nullptr);
        if (haveBand) tip += line("Brightness banding (lamp flicker)", QString("%1 %").arg(A.band_pct[k], 0, 'f', 1), "", nullptr);
        tip += "</table>";
        for (const QString& w : why) tip += w + "<br>";
        tip += QString("<span style='color:gray'>Placed at (%1, %2) px, scale %3, turned %4° against the reference frame</span></div></qt>")
                   .arg(A.T[k].tx, 0, 'f', 1).arg(A.T[k].ty, 0, 'f', 1).arg(std::hypot(A.T[k].zr, A.T[k].zi), 0, 'f', 4).arg(std::atan2(A.T[k].zi, A.T[k].zr) * kDeg, 0, 'f', 3);
        it->setToolTip(tip);
        if (flag) ++nWobble;
        if (flag) shifted_ << it;
        if (soft) soft_ << it;
        if (warped) { warped_ << it; ++nWarped; }
        if (k > 0 && sf.scatter(k) > worst) { worst = sf.scatter(k); worstk = it->data(Qt::UserRole).toInt(); }
        if (soft && (softest < 0 || sharp.ratio[k] < sharp.ratio[softest])) softest = k;
    }
    // the frame graph's numbers: the same as the rows', with each frame's place in the list as its shot number
    {
        QHash<QListWidgetItem*, int> shotOf;
        int shot = 0;
        for (int r = 0; r < frameList_->count(); ++r) {
            QListWidgetItem* o = frameList_->item(r);
            if (o->data(Qt::UserRole).toInt() >= 0 && !o->data(kDustRowRole).toBool()) shotOf[o] = ++shot;
        }
        framegraph::Run run;
        run.label = graphRun_.label;   // (kept until another folder opens)
        run.folder = QFileInfo(folder_).fileName();
        run.when = graphRun_.when;
        run.source = graphRun_.source;
        run.file = graphRun_.file;
        run.shiftLimit = sf.lim;
        run.sharpLimit = haveSharp ? sharp.threshold : NAN;
        run.warpLimit = haveRs ? warpThr : NAN;
        int last = 0;
        for (int k = 0; k < n; ++k) {
            const int idx = items[k]->data(Qt::UserRole).toInt();
            framegraph::Point p;
            p.shot = shotOf.value(items[k], last + 1);   // (a row taken out of the list: after the one before it)
            last = p.shot;
            p.name = QFileInfo(frames_[idx]).fileName();
            if (k > 0) {
                p.shift = sf.scatter(k);
                p.step = step[k];
            }
            if (haveSharp && sharp.ratio[k] > 0) p.sharp = sharp.ratio[k];
            if (haveRs) p.warp = A.rs_px[k];
            const QString t = frameTimes_.value(idx);
            if (const QDateTime d = QDateTime::fromString(t.left(19), "yyyy:MM:dd HH:mm:ss"); !t.isEmpty() && d.isValid()) {
                p.time = (double)d.toSecsSinceEpoch();
                if (t.size() > 20 && t[19] == '.') p.time += QString("0" + t.mid(19)).toDouble();   // the sub-seconds, any length
            }
            p.flags = (unsigned char)((shifted[k] ? framegraph::Shifted : 0) | (haveSharp && sharp.ratio[k] > 0 && sharp.soft[k] ? framegraph::Soft : 0) |
                                      (haveRs && A.rs_px[k] > warpThr ? framegraph::Warped : 0));
            p.ticked = items[k]->checkState() == Qt::Checked && frameList_->row(items[k]) >= 0;
            run.pts << p;
        }
        graphRun_ = run;
        graphItems_ = items;
        graphAct_->setEnabled(true);
        if (graphBtn_) graphBtn_->show();
        if (graph_) graph_->setLive(graphRun_);
    }
    wobble_ = QString("wobble: median step %1 px a frame, furthest from it %2 px (%3), %4 flagged")
                  .arg(med, 0, 'f', 2).arg(worst, 0, 'f', 2).arg(worstk >= 0 ? QFileInfo(frames_[worstk]).fileName() : "-").arg(nWobble);
    if (haveSharp) {
        wobble_ += QString("; sharpness: %1 soft frame%2 (focus energy under %3 of the neighbours')")
                       .arg(sharp.n_soft).arg(sharp.n_soft == 1 ? "" : "s").arg(sharp.threshold, 0, 'f', 2);
        if (softest >= 0)
            wobble_ += QString(", softest %1 at %2").arg(QFileInfo(frames_[items[softest]->data(Qt::UserRole).toInt()]).fileName()).arg(sharp.ratio[softest], 0, 'f', 2);
    }
    if (haveRs) wobble_ += QString("; rolling shutter: band-to-band displacement median %1 px, %2 warped frame%3 (above %4 px)")
                               .arg(A.rs_median_px, 0, 'f', 2).arg(nWarped).arg(nWarped == 1 ? "" : "s").arg(warpThr, 0, 'f', 2);
    if (haveBand) wobble_ += QString("; banding: flicker median %1 %, period %2 rows").arg(A.band_median_pct, 0, 'f', 2).arg(A.band_peak_cycles > 0 ? A.H / A.band_peak_cycles : 0);
    dropShifted_->setEnabled(!shifted_.isEmpty());
    dropSoft_->setEnabled(!soft_.isEmpty());
    dropWarped_->setEnabled(!warped_.isEmpty());
    labelled_ = QSet<QListWidgetItem*>(items.begin(), items.end());
    updateCheckLook();
}

static void untick(QList<QListWidgetItem*>& rows, QAction* act, QStatusBar* bar, const char* what) {
    for (QListWidgetItem* it : rows) it->setCheckState(Qt::Unchecked);
    bar->showMessage(QString("%1 %2 frame%3 unticked; press Render to stack without them.").arg(rows.size()).arg(what).arg(rows.size() == 1 ? "" : "s"));
    rows.clear();
    act->setEnabled(false);
}

void MainWindow::dropShifted() { untick(shifted_, dropShifted_, statusBar(), "shifted"); }
void MainWindow::dropSoft() { untick(soft_, dropSoft_, statusBar(), "soft"); }
void MainWindow::dropWarped() { untick(warped_, dropWarped_, statusBar(), "warped"); }

// ------------------------------------------------------------------------------------------------ the frame graph

void MainWindow::frameGraph() {
    if (graphRun_.empty()) { note("Check frames (F6) or a render measures the frames first.", 4000); return; }
    if (!graph_) {
        graph_ = new framegraph::Window({kShiftedColor, kSoftColor, kWarpedColor}, this);
        graph_->setAttribute(Qt::WA_DeleteOnClose, false);
        // a row still in the list, or nullptr (one taken out, whose dot stays on the graph)
        auto rowOf = [this](int k) -> QListWidgetItem* {
            if (k < 0 || k >= graphItems_.size()) return nullptr;
            QListWidgetItem* it = graphItems_[k];
            return frameList_->row(it) >= 0 ? it : nullptr;
        };
        connect(graph_, &framegraph::Window::showFrame, this, [this, rowOf](int k) {
            QListWidgetItem* it = rowOf(k);
            if (!it) { note("That frame was taken out of the list (Ctrl+Z in the list puts it back).", 4000); return; }
            frameList_->setCurrentItem(it);
            frameList_->scrollToItem(it);
        });
        connect(graph_, &framegraph::Window::setTicks, this, [this, rowOf](QList<int> ks, bool tick) {
            if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); return; }
            QStringList names;
            int gone = 0;
            for (int k : ks) {
                QListWidgetItem* it = rowOf(k);
                if (!it) { ++gone; continue; }
                if ((it->checkState() == Qt::Checked) == tick) continue;
                it->setCheckState(tick ? Qt::Checked : Qt::Unchecked);
                names << QFileInfo(frames_[it->data(Qt::UserRole).toInt()]).fileName();
            }
            if (names.isEmpty()) {
                if (gone) note("Those frames were taken out of the list (Ctrl+Z in the list puts them back).", 4000);
                return;
            }
            const QString what = names.size() == 1 ? names[0] : QString("%1 frames").arg(names.size());
            note(tick ? QString("%1 ticked again.").arg(what)
                      : QString("%1 unticked; press Render to stack without %2 (Ctrl+Z in the list ticks %2 again).").arg(what, names.size() == 1 ? "it" : "them"),
                 6000);
        });
        connect(graph_, &framegraph::Window::liveRenamed, this, [this](const QString& label) {
            graphRun_.label = label;
            graphRun_.file = graph_->live().file;   // (naming an unkept run keeps it)
            if (graphFile_.isEmpty() && !graphRun_.file.isEmpty()) {
                graphFile_ = graphRun_.file;
                graphSavedN_ = graphRun_.pts.size();
            }
        });
        graph_->setLive(graphRun_);
        syncGraphTicks();
    }
    graph_->show();
    graph_->raise();
    graph_->activateWindow();
}

void MainWindow::newGraphRun(const QString& source) {
    if (graphRun_.empty()) return;
    graphRun_.source = source;
    graphRun_.when = QDateTime::currentDateTime().toString(Qt::ISODate);
    // one file per opened folder: the first check or render of it, then any later one that measured as many frames
    // or more (all ticked again). A check after drops measures fewer: it is shown, and the stack as shot stays kept.
    if (graphFile_.isEmpty() || graphRun_.pts.size() >= graphSavedN_) {
        graphRun_.file = graphFile_;
        if (framegraph::saveRun(graphRun_)) {
            graphFile_ = graphRun_.file;
            graphSavedN_ = graphRun_.pts.size();
        } else {
            graphRun_.file.clear();
            DiagLog::write("frame graph: the measurements could not be written to the frame-checks folder");
        }
    } else
        graphRun_.file.clear();
    if (graph_) graph_->setLive(graphRun_);
}

void MainWindow::syncGraphTicks() {
    if (!graph_ || graphItems_.isEmpty()) return;
    QVector<char> t(graphItems_.size());
    for (int k = 0; k < graphItems_.size(); ++k)
        t[k] = frameList_->row(graphItems_[k]) >= 0 && graphItems_[k]->checkState() == Qt::Checked;
    graph_->setTicked(t);
}

void MainWindow::clearGraph() {
    graphRun_ = framegraph::Run();
    graphItems_.clear();
    graphFile_.clear();
    graphSavedN_ = 0;
    if (graphAct_) graphAct_->setEnabled(false);
    if (graphBtn_) graphBtn_->hide();
    if (graph_) graph_->clearLive();
}

// Check frames is filled while a ticked frame has no measurement from a check or a render, and outlined once all have
void MainWindow::updateCheckLook() {
    if (!checkBtn_) return;
    bool todo = false;
    for (int r = 0; r < frameList_->count() && !todo; ++r) {
        QListWidgetItem* o = frameList_->item(r);
        if (o->data(Qt::UserRole).toInt() < 0 || o->data(kDustRowRole).toBool()) continue;
        todo = o->checkState() == Qt::Checked && !labelled_.contains(o);
    }
    if (checkBtn_->property("done").toBool() == !todo) return;
    checkBtn_->setProperty("done", !todo);
    checkBtn_->style()->unpolish(checkBtn_);
    checkBtn_->style()->polish(checkBtn_);
}

void MainWindow::syncAllFramesBox() {
    syncGraphTicks();
    updateCheckLook();
    if (!allFrames_) return;
    int ticked = 0, total = 0;
    for (int r = 0; r < frameList_->count(); ++r) {
        QListWidgetItem* o = frameList_->item(r);
        if (o->data(Qt::UserRole).toInt() < 0 || o->data(kDustRowRole).toBool()) continue;
        ++total;
        if (o->checkState() == Qt::Checked) ++ticked;
    }
    QSignalBlocker block(allFrames_);
    allFrames_->setEnabled(total > 0);
    allFrames_->setCheckState(total == 0 || ticked == 0 ? Qt::Unchecked : ticked == total ? Qt::Checked : Qt::PartiallyChecked);
    allFrames_->setText(total == 0 ? "All frames" : ticked == total ? "All frames" : QString("%1 of %2 frames").arg(ticked).arg(total));
}

void MainWindow::tickAllFrames() {
    if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); return; }
    int n = 0;
    for (int r = 0; r < frameList_->count(); ++r) {
        QListWidgetItem* o = frameList_->item(r);
        if (o->data(Qt::UserRole).toInt() < 0 || o->data(kDustRowRole).toBool()) continue;
        if (o->checkState() != Qt::Checked) { o->setCheckState(Qt::Checked); ++n; }
    }
    note(n ? QString("%1 frame%2 ticked again; every frame is in the next render.").arg(n).arg(n == 1 ? "" : "s")
                               : QString("Every frame was ticked already."), 4000);
}

// The list is the stack order: sort its rows by file name (natural order, so IMG_9 precedes IMG_10) or by the capture
// time (the EXIF DateTimeOriginal read at folder open, the file's modification time for a frame without one). Rows of
// files left out of the stack (grey) go to the end; a second copy of a frame sorts with its original; ties keep the
// list's order; the selected row stays selected.
void MainWindow::sortFrames(bool byTime) {
    if (worker_.running()) { note(busyWhat() + "; the list can be changed when it has finished.", 4000); return; }
    if (frameList_->count() < 2) return;
    listCommand_ = true;
    QCollator coll;
    coll.setNumericMode(true);
    coll.setCaseSensitivity(Qt::CaseInsensitive);
    int noTime = 0;
    QStringList key(frames_.size());
    for (int i = 0; i < frames_.size(); ++i) {
        if (byTime) {
            key[i] = frameTimes_.value(i);
            if (key[i].isEmpty()) { key[i] = QFileInfo(frames_[i]).lastModified().toString("yyyy:MM:dd HH:mm:ss.zzz"); ++noTime; }
        } else key[i] = QFileInfo(frames_[i]).fileName();
    }
    QListWidgetItem* current = frameList_->currentItem();
    QList<QListWidgetItem*> rows;
    while (frameList_->count()) rows << frameList_->takeItem(0);
    std::stable_sort(rows.begin(), rows.end(), [&](QListWidgetItem* a, QListWidgetItem* b) {
        int ia = a->data(Qt::UserRole).toInt(), ib = b->data(Qt::UserRole).toInt();
        if (ia < 0 || ib < 0) return ia >= 0 && ib < 0;   // the greyed rows last, among themselves as they were
        int c = byTime ? QString::compare(key[ia], key[ib]) : coll.compare(key[ia], key[ib]);
        if (c == 0 && byTime) c = coll.compare(QFileInfo(frames_[ia]).fileName(), QFileInfo(frames_[ib]).fileName());
        return c < 0;
    });
    for (QListWidgetItem* r : rows) frameList_->addItem(r);
    if (current) { frameList_->setCurrentItem(current); frameList_->scrollToItem(current); }
    QString msg = byTime ? "Frames sorted by the time they were taken" : "Frames sorted by file name";
    if (byTime && noTime) msg += QString(" (%1 without a capture time in the file: their modification time was used)").arg(noTime);
    note(msg + ".", 6000);
}

// Ticked frames that cannot be opened, or are another size than the rest (deleted, being exported again, exported at
// another size since the folder was opened): named, unticked and greyed in the job's rows, so the next Render or
// Check frames goes on with the others.
void MainWindow::framesUnusable(const JobResultData& d, const QList<QListWidgetItem*>& items, bool check) {
    const auto& rej = d.align.rejected;
    const size_t total = d.align.paths.size();
    const bool all = rej.size() >= total, rows = (size_t)items.size() == total;
    QStringList lines;
    for (const auto& r : rej) {
        if (r.index < 0 || (size_t)r.index >= total) continue;
        const QString why = QString::fromStdString(r.why);
        if (lines.size() < 8) lines << QString("%1: %2").arg(QString::fromStdWString(d.align.paths[r.index].filename().wstring()), why);
        if (all || !rows) continue;
        QListWidgetItem* it = items[r.index];
        it->setCheckState(Qt::Unchecked);
        it->setForeground(Qt::gray);
        it->setToolTip(QString("Left out of the stack: %1.\nTick it again when the file is back as it was.").arg(why));
    }
    if ((int)rej.size() > lines.size()) lines << QString("… and %1 more").arg(rej.size() - lines.size());
    syncAllFramesBox();
    setStage(all ? QString("Stopped: none of the %1 ticked frames can be opened.").arg(total)
                 : QString("Stopped: %1 ticked frame%2 cannot be stacked (now unticked and grey in the list).").arg(rej.size()).arg(rej.size() == 1 ? "" : "s"));
    const QString nothing = check ? "Nothing was checked." : "Nothing was rendered.";
    QMessageBox::warning(this, "xLamina",
        all ? QString("None of the %1 ticked frames can be opened:\n\n%2\n\n%3 Is the drive with the frames still connected?").arg(total).arg(lines.join('\n'), nothing)
            : QString("%1 of the %2 ticked frames cannot be stacked:\n\n%3\n\n%4 %5 unticked now and grey in the list: press %6 the others, or put the "
                      "file%7 back as %8 and tick %9 again.")
                  .arg(rej.size()).arg(total).arg(lines.join('\n'), nothing, rej.size() == 1 ? "It is" : "They are",
                       check ? "Check frames or Render to go on with" : "Render to stack", rej.size() == 1 ? "" : "s",
                       rej.size() == 1 ? "it was" : "they were", rej.size() == 1 ? "it" : "them"));
}

void MainWindow::onFinished(std::shared_ptr<JobResultData> data) {
    if (bench_ && bench_->running()) return;   // the benchmark's runs are its own
    tick_.stop();
    listTick_.stop();
    if (markedItem_) markedItem_->setBackground(QBrush());
    liveItem_ = markedItem_ = nullptr;
    if (data->regions) {   // regions of the last render, rendered again: the render stays, the tiles go to the two-up viewer
        setBusy(false);
        resumeThumbnails();
        DiagLog::runEnd(data->rc == 3 ? "refine cancelled" : data->rc ? QString("refine failed, code %1, stage \"%2\": %3").arg(data->rc).arg(data->stage, data->error)
                                                                      : QString("refine done in %1 s").arg(data->seconds, 0, 'f', 1));
        setStage(data->rc == 3 ? "Refine cancelled." : data->rc ? "Refine finished with failures." : QString("Regions refined in %1 s.").arg(data->seconds, 0, 'f', 1));
        progress_->setValue(0);
        if (twoUp_) twoUp_->regionsDone(data);
        return;
    }
    if (data->composite) {   // images of the two-up viewer stacked again: the render stays, the outputs go back to the viewer
        setBusy(false);
        resumeThumbnails();
        DiagLog::runEnd(data->rc == 3 ? "composite cancelled" : data->rc ? QString("composite failed, code %1, stage \"%2\": %3").arg(data->rc).arg(data->stage, data->error)
                                                                         : QString("composite done in %1 s").arg(data->seconds, 0, 'f', 1));
        setStage(data->rc == 3 ? "Composite cancelled." : data->rc ? "The composite could not be made." : QString("Composite %1 made in %2 s.").arg(data->composite->label).arg(data->seconds, 0, 'f', 1));
        progress_->setValue(0);
        if (twoUp_) twoUp_->compositeDone(data);
        return;
    }
    if (data->check) {   // Check frames: the list's flags; the last render and its outputs stay
        checking_ = false;
        setBusy(false);
        resumeThumbnails();
        DiagLog::runEnd(data->rc == 3 ? "check cancelled" : data->rc ? QString("check failed, code %1, stage \"%2\": %3").arg(data->rc).arg(data->stage, data->error)
                                                                     : QString("check done in %1 s").arg(data->seconds, 0, 'f', 1));
        progress_->setValue(0);
        progressStatus_.clear();   // (the status bar kept "Aligning pairs" beside "Checked 200 frames")
        if (!noteHeld()) statusBar()->clearMessage();
        if (data->rc == 3) { setStage("Check cancelled."); return; }
        if (data->rc != 0 && data->fail.kind == stackcore::Fail::FramesUnusable && !data->align.rejected.empty()) { framesUnusable(*data, checkRun_, true); return; }
        if (data->rc != 0) {
            const QString msg = failureMessage(*data);
            QString first = msg.section('\n', 0, 0);
            if (first.endsWith(':')) first.chop(1);
            setStage("Check failed: " + first);
            QMessageBox::warning(this, "xLamina", msg);
            return;
        }
        check_ = data;
        checkItems_ = checkRun_;
        labelWobble(data->align, nullptr, &checkItems_);
        newGraphRun("check");
        QStringList flags;
        if (!shifted_.isEmpty()) flags << QString("%1 shifted").arg(shifted_.size());
        if (!soft_.isEmpty()) flags << QString("%1 soft").arg(soft_.size());
        if (!warped_.isEmpty()) flags << QString("%1 warped").arg(warped_.size());
        setStage(QString("Checked %1 frames in %2 s: %3").arg(data->align.paths.size()).arg(data->seconds, 0, 'f', 1)
                     .arg(flags.isEmpty() ? QString("no frames flagged.") : flags.join(", ") + " (coloured in the list; the Drop buttons untick them)."));
        return;
    }
    if (data->sweep) {   // the last render's outputs stay; the variants go to the two-up viewer
        setBusy(false);
        liveView_->hide();
        restoreViewAfterJob();
        resumeThumbnails();
        DiagLog::runEnd(data->rc == 3 ? "sweep cancelled" : data->rc ? QString("sweep failed, code %1, stage \"%2\": %3").arg(data->rc).arg(data->stage, data->error)
                                                                      : QString("sweep done in %1 s").arg(data->seconds, 0, 'f', 1));
        if (data->rc == 3) { setStage("Sweep cancelled."); return; }
        setStage(data->rc ? "Sweep finished with failures." : QString("Sweep done: %1 variants in %2 s.").arg(data->variants).arg(data->seconds, 0, 'f', 1));
        progress_->setValue(0);   // the bar empties when the work is done; its text says so
        const bool any = QFileInfo::exists(QDir(data->outDir).filePath("sweep.json"));
        if (data->rc) QMessageBox::warning(this, "xLamina", (any ? "Some of the sweep's variants failed.\n\n" : "The sweep failed.\n\n") + failureMessage(*data));
        if (any) { twoUp(); twoUp_->openSweep(data->outDir); }
        return;
    }
    // rendered, but the files could not be written: the images are here, so they are shown and can be saved elsewhere
    const bool unwritten = data->rc == 6 && !data->result.names.empty();
    const QString whyUnwritten = unwritten ? QDir::toNativeSeparators(QString::fromStdString(data->fail.detail)) : QString();
    DiagLog::runEnd(data->rc == 0 ? QString("done in %1 s").arg(data->seconds, 0, 'f', 1)
                    : data->rc == 3 ? QString("cancelled during \"%1\"").arg(data->stage)
                    : QString("FAILED: code %1, cause %2 (%3), stage \"%4\", first error: %5").arg(data->rc).arg((int)data->fail.kind)
                          .arg(QString::fromStdString(data->fail.detail), data->stage, data->error));
    if (unwritten) data->rc = 0;
    result_ = data;
    if (result_->align.W > 0) outFovFrac_ = (double)(result_->align.rect[2] - result_->align.rect[0] + 1) / result_->align.W;
    // the render's finish time first: B_2026-11-08_14-15-27_bicubic_s2_c32_b0
    result_->settingsTag = QDateTime::currentDateTime().toString("yyyy-MM-dd_HH-mm-ss") + "_" + jobTag_;
    // the output's field of view after the crop, last: the panel's FOV is the sensor width's at
    // the reference depth, so the output's is its share of the width, as the geometry report states it
    if (fov_->value() > 0 && result_->align.W > 0) {
        const auto& A = result_->align;
        result_->settingsTag += QString("_%1mm").arg(fov_->value() * (A.rect[2] - A.rect[0] + 1) / A.W, 0, 'f', 2);
    }
    result_->settingsTag += fallbackTag(result_->result);   // "_3strips", "_depth4": not the render that was asked for
    setBusy(false);
    liveView_->hide();
    resumeThumbnails();
    // the list's flags are this render's from here. One that ended before its alignment (cancelled, a frame that
    // cannot be read) measured nothing: the flags the last check or render found stay, with their Drop buttons.
    if (jobItems_.size() >= 2 && (int)data->align.T.size() == jobItems_.size()) {
        check_.reset();
        labelWobble(data->align, &data->result);
        newGraphRun("render");
    }
    if (data->rc != 0) restoreViewAfterJob();   // cancelled or failed: no output takes the last live view's place
    if (data->rc == 3) { setStage("Cancelled."); if (batchRunning_) batchFinish(true); return; }
    // ticked frames that cannot be opened, or are another size than the rest (deleted, being exported again, exported
    // at another size since the folder was opened): nothing was rendered. Named, unticked and greyed, so the next
    // Render stacks the others (the render used to go on without them, and said so only in the log)
    if (data->rc != 0 && data->fail.kind == stackcore::Fail::FramesUnusable && !data->align.rejected.empty() && !batchRunning_) {
        framesUnusable(*data, jobItems_, false);
        return;
    }
    if (data->rc != 0) {
        const QString msg = failureMessage(*data);
        QString first = msg.section('\n', 0, 0);   // the bar and the batch's list take the message's first line
        if (first.endsWith(':')) first.chop(1);
        if (data->fail.kind == stackcore::Fail::FileRead || data->fail.kind == stackcore::Fail::FileWrite) first += " (" + QString::fromStdString(data->fail.detail).section(':', 0, 0) + ")";
        setStage("Failed: " + first);
        if (batchRunning_) {   // no box in a batch: note it and go on
            batchLog_ << QString("%1: FAILED (%2)").arg(QDir::toNativeSeparators(batchCurrent_), first);
            // a driver that stopped answering fails every folder that follows: the batch ends here
            if (data->fail.kind == stackcore::Fail::GpuFault) {
                batchLog_ << "The graphics driver stopped responding: close xLamina, open it again and run the rest of the batch.";
                QTimer::singleShot(0, this, [this] { batchFinish(true); });
            } else QTimer::singleShot(0, this, &MainWindow::batchNext);
        } else {
            QMessageBox box(QMessageBox::Warning, "xLamina", msg, QMessageBox::Ok, this);
            QPushButton* log = box.addButton("Show the log", QMessageBox::ActionRole);
            QPushButton* rep = box.addButton("Save a report…", QMessageBox::ActionRole);
            box.exec();
            if (box.clickedButton() == log) { if (QDockWidget* d = findChild<QDockWidget*>("log")) { d->show(); d->raise(); } }
            if (box.clickedButton() == rep) reportProblem();
        }
        return;
    }
    // what the render gave up to fit the memory is said where the result is announced, not only in the log
    const QString gaveUp = fallbackWords(data->result);
    const QString gaveUpNote = gaveUp.isEmpty() ? QString() : QString(" GPU memory was short: rendered %1.").arg(gaveUp);
    if (unwritten) setStage(QString("Rendered in %1 s, but NOT written to the output folder. Use Save as.").arg(data->seconds, 0, 'f', 1) + gaveUpNote);
    else setStage(QString("Done in %1 s%4 (alignment %2 s, fusion %3 s).").arg(data->seconds, 0, 'f', 1).arg(data->align.seconds, 0, 'f', 1).arg(data->result.seconds, 0, 'f', 1)
                      .arg(data->stack && data->stack->po.g.scale < 1.0 ? ", at half resolution" : "")
                  // written into the stack's own folder, not the panel's: placeOutputs
                  + (QDir::cleanPath(QDir::fromNativeSeparators(data->outDir)).compare(QDir::cleanPath(QDir::fromNativeSeparators(outDir_->text())), Qt::CaseInsensitive) == 0 || outDir_->text().isEmpty()
                         ? QString() : QString(" Files in %1.").arg(QFileInfo(data->outDir).fileName())) + gaveUpNote);   // (Output stays on Half between sessions)
    progress_->setValue(0);   // the bar empties when the work is done; its text says so
    setStatusGeometry(*data);
    depthStyle_.lo = 0;   // the range belongs to a stack: the new one starts on all of its frames
    depthStyle_.hi = -1;
    depthIdx_.clear();
    depthHas_.clear();
    hoverFrame_ = -1;
    lockedFrame_ = -1;
    depthBar_->setFrames((int)data->align.paths.size());
    depthBar_->setStyle(depthStyle_);
    rebuildTabs();
    tabs_->setCurrentIndex(0);
    showOutput(0);
    // an open compare window takes the new outputs at once (it went on showing the render before, and Retouch
    // worked on that one); a closed one is fed when it is opened
    if (twoUp_ && twoUp_->isVisible() && !batchRunning_) feedCompare();
    if (unwritten && !batchRunning_)
        QMessageBox::warning(this, "xLamina", QString("The render finished, but its files could not be written:\n%1\n\n"
                                                      "The images are still here: look at them, and use Save as to keep them somewhere else. "
                                                      "They are lost when the next render starts or xLamina closes.").arg(whyUnwritten));
    if (batchRunning_) {
        if (unwritten) batchLog_ << QString("%1: rendered but NOT WRITTEN (%2)").arg(QDir::toNativeSeparators(batchCurrent_), whyUnwritten);
        else {
            ++batchDone_;
            batchLog_ << QString("%1: %2 frames in %3 s -> %4").arg(QDir::toNativeSeparators(batchCurrent_)).arg(data->align.paths.size())
                             .arg(data->seconds, 0, 'f', 1).arg(QDir::toNativeSeparators(data->outDir));
        }
        QTimer::singleShot(0, this, &MainWindow::batchNext);
    }
}

// ----------------------------------------------------------------------------- batch

QStringList MainWindow::frameFilesIn(const QString& dir) {
    QStringList pats;
    for (const std::string& p : frame_file_patterns()) pats << QString::fromStdString(p);
    QStringList files = QDir(dir).entryList(pats, QDir::Files, QDir::Name);
    files.removeDuplicates();
    // as a person reads the names: digits as numbers, case ignored (frame9 before frame10; plain code order stacked
    // unpadded numbering as 1, 10, 100, 11, ...). The same order as Render > Sort frames by name.
    QCollator coll;
    coll.setNumericMode(true);
    coll.setCaseSensitivity(Qt::CaseInsensitive);
    std::stable_sort(files.begin(), files.end(), [&](const QString& a, const QString& b) { return coll.compare(a, b) < 0; });
    return files;
}

void MainWindow::batch() { batchDialog({}); }

// The queue: folders to render one after the other with the Render panel's settings as they are at Start.
// Each folder is opened as File > Open folder would open it (every frame ticked) and rendered; its outputs
// and report.json go to <folder>_stacker. A folder that fails or holds no stack is noted and skipped.
void MainWindow::batchDialog(const QStringList& preset) {
    if (batchRunning_ || worker_.running() || (bench_ && bench_->running())) {
        note(busyWhat() + "; queue a batch when it has finished.", 4000);
        return;
    }
    QDialog dlg(this);
    dlg.setWindowTitle("Batch render");
    dlg.setWindowFlag(Qt::WindowContextHelpButtonHint, false);
    dlg.resize(680, 440);
    dlg.setAcceptDrops(false);
    QVBoxLayout* vl = new QVBoxLayout(&dlg);
    QLabel* note = new QLabel("The folders are rendered one after the other with the Render panel's current settings (outputs, field of view, "
                              "preferences). Each folder's outputs and report.json go to <folder>_stacker beside it.");
    note->setWordWrap(true);
    vl->addWidget(note);
    QListWidget* list = new QListWidget;
    list->setSelectionMode(QAbstractItemView::ExtendedSelection);
    vl->addWidget(list, 1);
    QLabel* count = new QLabel;
    vl->addWidget(count);
    QPushButton* start = new QPushButton("Start");
    auto refresh = [&] {
        count->setText(list->count() == 0 ? "No folders yet." : QString("%1 folder%2 queued.").arg(list->count()).arg(list->count() == 1 ? "" : "s"));
        start->setEnabled(list->count() > 0);
    };
    // a folder joins the queue when it holds at least two frame files and is not there yet
    auto add = [&](const QString& dir) {
        QString d = QDir::toNativeSeparators(QDir(dir).absolutePath());
        for (int i = 0; i < list->count(); ++i) if (list->item(i)->text().compare(d, Qt::CaseInsensitive) == 0) return false;
        int n = frameFilesIn(dir).size();
        if (n < 2) return false;
        QListWidgetItem* it = new QListWidgetItem(d);
        it->setToolTip(QString("%1 image files").arg(n));
        list->addItem(it);
        return true;
    };
    for (const QString& p : preset) add(p);
    QSettings s = appSettings();
    QHBoxLayout* bl = new QHBoxLayout;
    QPushButton* addOne = new QPushButton("Add folder…");
    QPushButton* addSub = new QPushButton("Add subfolders of…");
    addSub->setToolTip("Adds every folder directly inside the chosen one that holds at least two image files\n(folders named ..._stacker, the outputs of earlier renders, are left out).");
    QPushButton* remove = new QPushButton("Remove");
    QPushButton* clear = new QPushButton("Clear");
    QPushButton* close = new QPushButton("Close");
    start->setDefault(true);
    for (QPushButton* b : {addOne, addSub, remove, clear}) bl->addWidget(b);
    bl->addStretch(1);
    bl->addWidget(start);
    bl->addWidget(close);
    vl->addLayout(bl);
    auto startDir = [&] { return s.value("batch/lastDir", folder_.isEmpty() ? recent_.value(0) : QFileInfo(folder_).absolutePath()).toString(); };
    connect(addOne, &QPushButton::clicked, &dlg, [&] {
        QString d = QFileDialog::getExistingDirectory(&dlg, "A folder with a stack's frames", startDir());
        if (d.isEmpty()) return;
        s.setValue("batch/lastDir", QFileInfo(d).absolutePath());
        if (!add(d)) count->setText(QString("%1 is already queued or holds fewer than two image files.").arg(QDir::toNativeSeparators(d)));
        else refresh();
    });
    connect(addSub, &QPushButton::clicked, &dlg, [&] {
        QString d = QFileDialog::getExistingDirectory(&dlg, "A folder whose subfolders are the stacks", startDir());
        if (d.isEmpty()) return;
        s.setValue("batch/lastDir", d);
        int added = 0;
        for (const QString& sub : QDir(d).entryList(QDir::Dirs | QDir::NoDotAndDotDot, QDir::Name))
            if (!sub.endsWith("_stacker", Qt::CaseInsensitive) && add(QDir(d).filePath(sub))) ++added;
        refresh();
        if (!added) count->setText("No subfolder there holds two or more image files.");
    });
    connect(remove, &QPushButton::clicked, &dlg, [&] { qDeleteAll(list->selectedItems()); refresh(); });
    connect(clear, &QPushButton::clicked, &dlg, [&] { list->clear(); refresh(); });
    connect(close, &QPushButton::clicked, &dlg, &QDialog::reject);
    connect(start, &QPushButton::clicked, &dlg, [&] {
        if (selectedOutputs().empty()) { count->setText("Tick at least one output in the Render panel first."); return; }
        dlg.accept();
    });
    refresh();
    if (dlg.exec() != QDialog::Accepted || list->count() == 0) return;
    QStringList dirs;
    for (int i = 0; i < list->count(); ++i) dirs << QDir::fromNativeSeparators(list->item(i)->text());
    startBatch(dirs);
}

void MainWindow::startBatch(const QStringList& dirs) {
    if (batchRunning_ || worker_.running() || dirs.isEmpty()) return;
    batchQueue_ = dirs;
    batchLog_.clear();
    batchTotal_ = batchQueue_.size();
    batchDone_ = 0;
    batchRunning_ = true;
    batchAct_->setEnabled(false);
    batchClock_.start();
    batchNext();
}

void MainWindow::batchSkip(const QString& why) {
    batchSkipped_ = true;
    batchLog_ << QString("%1: skipped (%2)").arg(QDir::toNativeSeparators(batchCurrent_), why);
}

void MainWindow::batchNext() {
    if (!batchRunning_) return;
    if (worker_.running()) { QTimer::singleShot(200, this, &MainWindow::batchNext); return; }   // the worker's thread is still winding down
    if (batchQueue_.isEmpty()) { batchFinish(false); return; }
    batchCurrent_ = batchQueue_.takeFirst();
    batchSkipped_ = false;
    openFolder(batchCurrent_);
    if (!batchSkipped_ && (QDir(folder_) != QDir(batchCurrent_) || frames_.size() < 2)) batchSkip("no two frames of one size");
    if (!batchSkipped_) {
        setWindowTitle(windowTitle() + QString("  [batch %1 of %2]").arg(batchTotal_ - batchQueue_.size()).arg(batchTotal_));
        render();
        if (!worker_.running()) batchSkip("the render could not start");
    }
    if (batchSkipped_) QTimer::singleShot(0, this, &MainWindow::batchNext);
}

void MainWindow::batchFinish(bool cancelled) {
    batchRunning_ = false;
    batchAct_->setEnabled(true);
    batchQueue_.clear();
    double took = batchClock_.elapsed() / 1000.0;
    QString sum = QString("Batch %1: %2 of %3 folders rendered in %4.").arg(cancelled ? "cancelled" : "done").arg(batchDone_).arg(batchTotal_)
                      .arg(took < 120 ? QString("%1 s").arg(took, 0, 'f', 0) : QString("%1 min").arg(took / 60, 0, 'f', 1));
    onLog("");
    onLog(sum);
    for (const QString& l : batchLog_) onLog("  " + l);
    setStage(sum + (batchDone_ < batchTotal_ ? " See the log." : ""));
    statusBar()->showMessage(sum);
    if (!folder_.isEmpty()) setWindowTitle(QString("xLamina %1 — %2").arg(XLAMINA_VERSION, QDir::toNativeSeparators(folder_)));
}

QImage MainWindow::outputImage(const QString& name) {
    if (compare_.contains(name)) return compare_[name];
    if (cache_.contains(name)) return cache_[name];
    if (!result_) return QImage();
    const auto& R = result_->result;
    QImage img;
    if (name == "depth") {
        if (hasDepth()) img = depthImage(R.depth.data(), R.w, R.h, (int)result_->align.paths.size(), depthStyle_);
    } else {
        for (size_t i = 0; i < R.names.size(); ++i)
            if (QString::fromStdString(R.names[i]) == name) { img = forDisplay(toQImage(R.images[i].data(), R.w, R.h)); break; }
    }
    if (!img.isNull()) cache_[name] = img;
    return img;
}

void MainWindow::showOutput(int tab) {
    if (tab < 0 || tab >= tabs_->count()) return;
    QString name = tabs_->tabText(tab);
    QImage img = outputImage(name);
    if (img.isNull()) return;
    current_ = name;
    paneLive_ = false;
    const bool onDepth = name == "depth" && !compare_.contains(name);
    depthBar_->setVisible(onDepth);
    view_->setPrecise(onDepth);   // a crosshair on the depth map: the pixel under the cursor is plain
    view_->setCursorNote({});
    hoverFrame_ = -1;
    updateDepthHighlight();
    view_->setImage(img, true);   // the zoomed area carries over from the live view / the other outputs
    // an output stands for the crop's share of the field of view; a comparison image only when it is the same size
    // as the render's outputs (another program's stack of these frames may be cropped differently: no scale then)
    {
        bool same = !compare_.contains(name);
        if (!same && result_ && result_->rc == 0 && !result_->result.names.empty()) {
            const QImage o = outputImage(QString::fromStdString(result_->result.names.front()));
            same = !o.isNull() && o.size() == img.size();
        }
        setViewScale(same ? outFovFrac_ : 0);
        if (same && result_ && result_->align.W > 0 && result_->align.H > 0) {   // the outputs' crop of the frame: the measured lines keep their places
            const auto& A = result_->align;
            setMeasureSpace(QRectF((double)A.rect[0] / A.W, (double)A.rect[1] / A.H, (double)(A.rect[2] - A.rect[0] + 1) / A.W, (double)(A.rect[3] - A.rect[1] + 1) / A.H));
        }
    }
    view_->setLabel(compare_.contains(name) ? name + "  (comparison)" : name);
    statusBar()->showMessage(QString("%1 — %2 x %3%4").arg(name).arg(img.width()).arg(img.height()).arg(compare_.contains(name) ? " (comparison image)" : ""));
    view_->setStepKeys(onDepth);   // the arrow keys step the depth map's layers there
    if (onDepth && lockedFrame_ >= 0) lockDepthFrame(lockedFrame_);   // a held layer is still held on coming back to the map
}

// The middle button on a comparison tab closes it (the tab's tooltip has always said so).
bool MainWindow::eventFilter(QObject* o, QEvent* e) {
    if (o == tabs_ && e->type() == QEvent::MouseButtonRelease) {
        auto* me = static_cast<QMouseEvent*>(e);
        const int t = me->button() == Qt::MiddleButton ? tabs_->tabAt(me->position().toPoint()) : -1;
        if (t >= 0 && compare_.contains(tabs_->tabText(t))) {
            const QString name = tabs_->tabText(t);
            compare_.remove(name);
            comparePaths_.remove(name);
            cache_.remove(name);
            rebuildTabs();
            if (tabs_->count()) showOutput(tabs_->currentIndex());
            else { current_.clear(); view_->setImage(QImage(), false); view_->setLabel({}); }
            setBusy(worker_.running());
            note(QString("%1 closed.").arg(name), 4000);
            return true;
        }
    }
    return QMainWindow::eventFilter(o, e);
}

void MainWindow::saveCurrent() {
    // a frame is on screen (one was clicked in the list): Save as means the output of the current tab
    if ((current_.isEmpty() || current_ == "frame") && tabs_->count() > 0 && tabs_->currentIndex() >= 0) showOutput(tabs_->currentIndex());
    if (current_.isEmpty() || current_ == "frame") { note("Nothing to save yet: render first.", 5000); return; }
    bool isCompare = compare_.contains(current_);
    if (!result_ && !isCompare) return;
    // a render's file carries its finish time, settings and output field of view:
    // B_2026-11-08_14-15-27_bicubic_s2_c32_b0_1.49mm.tif (interpolation, smoothing, C and B radii, FOV after the
    // crop); the engine itself writes B.tif etc. to the output folder
    QString base = isCompare ? QFileInfo(current_).completeBaseName() + "_copy"
                             : (result_->settingsTag.isEmpty() ? current_ : current_ + "_" + result_->settingsTag);
    // the format: 16-bit TIFF with the frames' profile, or JPEG at 100 % / PNG of the displayed sRGB image; the last
    // choice is remembered
    const QString fTif = "16-bit TIFF (*.tif)", fJpg = "JPEG, 100 % quality (*.jpg)", fPng = "PNG (*.png)";
    QString filter = isCompare ? fPng + ";;" + fJpg : fTif + ";;" + fJpg + ";;" + fPng;
    QString selected = isCompare ? fPng : appSettings().value("save/format", fTif).toString();
    if (!filter.contains(selected)) selected = isCompare ? fPng : fTif;
    QString ext = selected == fJpg ? ".jpg" : selected == fPng ? ".png" : ".tif";
    // beside the render's own files (another stack may hold the panel's folder: placeOutputs)
    QString def = QDir(result_ && !result_->outDir.isEmpty() ? result_->outDir : outDir_->text().isEmpty() ? folder_ + "_stacker" : outDir_->text()).filePath(base + ext);
    QString fn = QFileDialog::getSaveFileName(this, "Save " + current_, def, filter, &selected);
    if (fn.isEmpty()) return;
    if (!isCompare) appSettings().setValue("save/format", selected);
    // the chosen format decides the extension when the name has none of the three
    if (!fn.endsWith(".tif", Qt::CaseInsensitive) && !fn.endsWith(".tiff", Qt::CaseInsensitive) && !fn.endsWith(".jpg", Qt::CaseInsensitive)
        && !fn.endsWith(".jpeg", Qt::CaseInsensitive) && !fn.endsWith(".png", Qt::CaseInsensitive))
        fn += selected == fJpg ? ".jpg" : selected == fPng ? ".png" : ".tif";
    bool ok = false;
    QString why;
    QApplication::setOverrideCursor(Qt::WaitCursor);
    try {
        if (!isCompare && (fn.endsWith(".tif", Qt::CaseInsensitive) || fn.endsWith(".tiff", Qt::CaseInsensitive))) {
            const auto& R = result_->result;
            std::string w;
            for (size_t i = 0; i < R.names.size(); ++i)
                if (QString::fromStdString(R.names[i]) == current_) ok = write_tiff_rgb16(fn.toStdString(), R.images[i], R.w, R.h, R.icc, &w);   // the frames' profile
            if (current_ == "depth") {   // the map's picture as it is on screen, through the engine's writer (no TIFF writer of Qt's is shipped)
                const QImage d = outputImage("depth").convertToFormat(QImage::Format_RGB888);
                std::vector<float> px((size_t)d.width() * d.height() * 3);
                for (int y = 0; y < d.height(); ++y) {
                    const uchar* row = d.constScanLine(y);
                    float* out = px.data() + (size_t)y * d.width() * 3;
                    for (int x = 0; x < d.width() * 3; ++x) out[x] = row[x] / 255.f;
                }
                ok = !d.isNull() && write_tiff_rgb16(fn.toStdString(), px, d.width(), d.height(), {}, &w);
            }
            why = QString::fromStdString(w);
        } else {
            QImageWriter w(fn);   // JPEG / PNG: the displayed (sRGB) image, 8 bits per channel
            w.setQuality(100);
            ok = w.write(outputImage(current_));
            if (!ok) why = w.errorString();
        }
    } catch (const std::bad_alloc&) { why = "this PC ran out of memory (RAM)"; }
    QApplication::restoreOverrideCursor();
    if (ok) { note(QString("Saved %1").arg(QDir::toNativeSeparators(fn)), 8000); return; }
    // (a line in the status bar for five seconds: the file was taken for saved)
    QMessageBox::warning(this, "xLamina", QString("The image was NOT saved:\n%1\n\n%2").arg(QDir::toNativeSeparators(fn), why.isEmpty() ? QString("The file could not be written.") : why));
}

void MainWindow::openOutputFolder() {
    QString d = result_ && !result_->outDir.isEmpty() ? result_->outDir : outDir_->text();
    if (d.isEmpty() || !QDir(d).exists()) { note("No output folder yet.", 3000); return; }
    openFolderInExplorer(d);
}

// ----------------------------------------------------------------------------- tools

void MainWindow::benchmark() {
    if (bench_) { bench_->raise(); bench_->activateWindow(); return; }
    if (worker_.running()) { note(busyWhat() + "; the benchmark can start when it has finished.", 4000); return; }
    JobOptions jo;
    QStringList frames;
    if (!folder_.isEmpty()) {
        buildJob(jo, false);
        for (const auto& p : jo.align.paths) frames << QString::fromStdWString(p);
    } else {
        jo.stack.outputs = selectedOutputs();
        if (jo.stack.outputs.empty()) jo.stack.outputs = {"B", "C"};
        jo.stack.c_smoothing = smoothing_->value();
        jo.stack.po.c_radius_px = cradius_->value();
        jo.stack.po.g.scale = scale_->currentIndex() == 0 ? 1.0 : 0.5;
        jo.stack.po.g.interp = interp_->currentIndex();
    }
    if (frames.size() < 2) frames.clear();
    bench_ = new BenchmarkDialog(worker_, jo, frames, QDir::toNativeSeparators(folder_), perfFromUi(), this);
    bench_->setAttribute(Qt::WA_DeleteOnClose);
    connect(bench_, &BenchmarkDialog::applySettings, this, [this](PerfSettings p) {
        perfToUi(p);
        saveSettings();
        note("Performance settings applied: " + p.summary(), 8000);
    });
    // Render is held while the benchmark runs; the main window shows no live view of its runs
    connect(bench_, &BenchmarkDialog::runningChanged, this, [this](bool on) {
        renderBtn_->setEnabled(!on);
        renderAct_->setEnabled(!on);
        if (on) setStage("Benchmark running…");
        else { progress_->setValue(0); setStage(result_ ? QString("Done in %1 s.").arg(result_->seconds, 0, 'f', 1) : "Benchmark finished."); }
    });
    bench_->show();
}

void MainWindow::autoBenchmark(bool sample, const QString& reportPath) {
    benchmark();
    if (!bench_) return;
    connect(bench_, &QObject::destroyed, qApp, &QApplication::quit, Qt::QueuedConnection);
    bench_->autoRun(sample, reportPath);
}

// ----------------------------------------------------------------------------- updates

void MainWindow::checkForUpdates() {
    updateManual_ = true;
    if (update_.valid()) { showUpdate(); return; }   // the start-up check already found one
    if (updater_.busy()) return;
    note("Checking GitHub for the latest release…", 4000);
    updater_.check();
}

void MainWindow::onUpdateAvailable(const ReleaseInfo& r) {
    update_ = r;
    bool skipped = appSettings().value("updates/skip").toString() == r.tag;
    updateBtn_->setText(QString("Update to %1").arg(r.version));
    updateBtn_->setToolTip(QString("xLamina %1 is available (this is %2). Click to read what changed and update.").arg(r.version, XLAMINA_VERSION));
    updateAct_->setVisible(!skipped || updateManual_);
#ifdef XLAMINA_TEST_HOOKS
    if (!testEnv("XLAMINA_NOTES_DUMP").isEmpty()) updateManual_ = true;   // test aid: the dialog opens by itself (below)
#endif
    if (updateManual_) { updateManual_ = false; showUpdate(); }
    else if (!skipped) note(QString("xLamina %1 is available: the Update button at the right of the toolbar.").arg(r.version), 12000);
}

void MainWindow::showUpdate() {
    if (!update_.valid()) return;
    if (updateDlg_) { updateDlg_->raise(); updateDlg_->activateWindow(); return; }
    QDialog* d = new QDialog(this);
    updateDlg_ = d;
    d->setAttribute(Qt::WA_DeleteOnClose);
    d->setWindowTitle(QString("xLamina %1 is available").arg(update_.version));
    d->resize(680, 520);
    QVBoxLayout* l = new QVBoxLayout(d);
    l->addWidget(new QLabel(QString("<b>xLamina %1</b> is available; this is %2.").arg(update_.version, XLAMINA_VERSION)));
    QTextBrowser* notes = new NotesBrowser(update_.notes.isEmpty() ? QString("No release notes.") : update_.notes);
    l->addWidget(notes, 1);
    QLabel* page = new QLabel(QString("<a href=\"%1\">Release page</a> · %2 MB").arg(update_.page.toHtmlEscaped()).arg(update_.size / 1048576.0, 0, 'f', 1));
    page->setOpenExternalLinks(true);
    l->addWidget(page);
#ifdef XLAMINA_TEST_HOOKS
    // test aid, XLAMINA_NOTES_DUMP=FILE: what the notes became, what each picture named in them resolved to, and
    // the link under them
    if (const QString dump = testEnv("XLAMINA_NOTES_DUMP"); !dump.isEmpty()) {
        QFile f(dump);
        if (f.open(QIODevice::WriteOnly | QIODevice::Text)) {
            QString pics;
            for (QTextBlock b = notes->document()->begin(); b.isValid(); b = b.next())
                for (auto it = b.begin(); !it.atEnd(); ++it)
                    if (it.fragment().charFormat().isImageFormat()) {
                        const QString name = it.fragment().charFormat().toImageFormat().name();
                        const QImage img = notes->document()->resource(QTextDocument::ImageResource, QUrl(name)).value<QImage>();
                        pics += QString("picture %1 -> %2 x %3\n").arg(name).arg(img.width()).arg(img.height());
                    }
            f.write((notes->toHtml() + "\n---\n" + pics + "page: " + page->text() + "\n").toUtf8());
        }
    }
#endif
    QProgressBar* bar = new QProgressBar;
    bar->setRange(0, 1000);
    bar->hide();
    l->addWidget(bar);
    QLabel* state = new QLabel;
    state->setWordWrap(true);
    l->addWidget(state);
    QDialogButtonBox* bb = new QDialogButtonBox;
    QPushButton* go = bb->addButton("Update and restart", QDialogButtonBox::AcceptRole);
    QPushButton* skip = bb->addButton("Skip this version", QDialogButtonBox::DestructiveRole);
    QPushButton* later = bb->addButton("Later", QDialogButtonBox::RejectRole);
    l->addWidget(bb);
    go->setDefault(true);
    QString here = QDir::toNativeSeparators(QCoreApplication::applicationDirPath());
    bool writable = Updater::canWriteAppDir();
    bool busy = rendering() || (bench_ && bench_->running());
    if (!writable) {
        go->setText("Open download page");
        state->setText(QString("This xLamina cannot write to its own folder (%1): download the zip and unpack it there yourself.").arg(here));
    } else if (busy) {
        go->setEnabled(false);
        state->setText(busyWhat() + ": update when it has finished.");
    } else {
        state->setText(QString("The new version replaces this one in %1 and xLamina restarts. Your settings are kept.").arg(here));
    }
    auto enable = [go, skip](bool on) { go->setEnabled(on); skip->setEnabled(on); };   // Later stays: it cancels a download
    connect(later, &QPushButton::clicked, d, &QDialog::reject);
    connect(skip, &QPushButton::clicked, d, [this, d] {
        appSettings().setValue("updates/skip", update_.tag);
        updateAct_->setVisible(false);
        d->reject();
    });
    connect(d, &QObject::destroyed, this, [this] { updater_.abort(); });   // Later / the close box cancel a download
    connect(go, &QPushButton::clicked, d, [this, bar, state, enable, writable] {
        if (!writable) { QDesktopServices::openUrl(QUrl(update_.page)); return; }
        if (rendering() || updater_.busy()) return;
        enable(false);
        bar->show();
        state->setText("Downloading…");
        updater_.download(update_);
    });
    connect(&updater_, &Updater::downloadProgress, d, [bar](qint64 got, qint64 total) {
        if (total > 0) { bar->setRange(0, 1000); bar->setValue((int)(got * 1000 / total)); }
        else bar->setRange(0, 0);
    });
    connect(&updater_, &Updater::failed, d, [bar, state, enable](const QString& why) {
        bar->hide();
        state->setText("<span style=\"color:#e05050\">" + why.toHtmlEscaped() + "</span>");
        enable(true);
    });
    connect(&updater_, &Updater::downloaded, d, [this, d, bar, state, enable](const QString& zip) {
        state->setText("Installing…");
        bar->setRange(0, 0);
        QCoreApplication::processEvents(QEventLoop::ExcludeUserInputEvents);   // show it: the swap takes a second or two
        QString err = Updater::install(zip);
        if (!err.isEmpty()) {
            bar->hide();
            state->setText("<span style=\"color:#e05050\">" + err.toHtmlEscaped() + "</span> Nothing was changed.");
            enable(true);
            return;
        }
        state->setText("Restarting…");
        saveSettings();
        d->disconnect(this);   // the destroyed handler would abort nothing, but keep it quiet
        Updater::restart({"--updated-from", XLAMINA_VERSION});
        QTimer::singleShot(0, qApp, &QCoreApplication::quit);
    });
    d->show();
}

void MainWindow::notifyUpdated(const QString& from) {
    QString line = QString("Updated to xLamina %1 (from %2). Help > What's new lists the changes.").arg(XLAMINA_VERSION, from);
    note(line, 15000);
    onLog(line);
    QTimer::singleShot(600, this, &MainWindow::whatsNew);   // after an update: what it brought
}

// The changes of each version, the newest first: CHANGELOG.md of the repository, built into the program so that it
// is there without a file beside it or a connection.
QString MainWindow::changelogText() {
    QFile f(":/CHANGELOG.md");
    return f.open(QIODevice::ReadOnly) ? QString::fromUtf8(f.readAll()) : QString();
}

QDialog* MainWindow::whatsNewDialog(QWidget* parent) {
    const QString text = changelogText();
    QDialog* dlg = new QDialog(parent);
    dlg->setWindowTitle(QString("What's new: xLamina %1").arg(XLAMINA_VERSION));
    dlg->resize(760, 680);
    QVBoxLayout* l = new QVBoxLayout(dlg);
    QTextBrowser* view = new QTextBrowser;
    view->setOpenExternalLinks(true);
    view->document()->setDocumentMargin(14);
    view->setMarkdown(text.isEmpty() ? QString("The list of changes is missing from this build.") : text);
    l->addWidget(view);
    QDialogButtonBox* box = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(box, &QDialogButtonBox::rejected, dlg, &QDialog::reject);
    l->addWidget(box);
    return dlg;
}

void MainWindow::whatsNew() {
    QDialog* dlg = whatsNewDialog(this);
    dlg->exec();
    dlg->deleteLater();
}

void MainWindow::selfUpdate() {
    connect(&updater_, &Updater::available, this, [this](const ReleaseInfo& r) { updater_.download(r); });
    connect(&updater_, &Updater::downloaded, this, [this](const QString& zip) {
        QString err = Updater::install(zip);
        if (!err.isEmpty()) { onLog("Self-update: " + err); return; }
        saveSettings();
        Updater::restart({"--updated-from", XLAMINA_VERSION});
        QTimer::singleShot(0, qApp, &QCoreApplication::quit);
    });
    updater_.check();
}

// File > Preferences: what is not a render setting. General (theme, updates, developer controls), Performance (the
// hardware group, moved out of the Render column) and System (this machine, read-only; it was in About, where the
// long lines wrapped). Built once; the Performance group is reparented into it.
void MainWindow::preferences() {
    if (prefsDlg_) { prefsDlg_->show(); prefsDlg_->raise(); prefsDlg_->activateWindow(); return; }
    QDialog* d = new QDialog(this);
    prefsDlg_ = d;
    d->setWindowTitle("Preferences");
    d->resize(640, 460);
    QVBoxLayout* l = new QVBoxLayout(d);
    QTabWidget* tabs = new QTabWidget;
    l->addWidget(tabs, 1);

    // ---- General
    QWidget* gen = new QWidget;
    QFormLayout* gf = new QFormLayout(gen);
    gf->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    QComboBox* theme = new QComboBox;
    theme->addItem("Dark", "dark");
    theme->addItem("Light", "light");
    theme->addItem("System (after restart)", "system");
    theme->setCurrentIndex(std::max(0, theme->findData(theme_)));
    connect(theme, &QComboBox::currentIndexChanged, this, [this, theme](int i) { setTheme(theme->itemData(i).toString()); });
    gf->addRow("Theme", theme);
    gf->addRow("Interpolation", interp_);   // the warp's resampling filter, built with the Render column (its setting and file-name tag)
    gf->addRow("Soft frame below", softCutoff_);
    gf->addRow("Rolling shutter", fixRs_);   // built with the Render column (its settings and file-name tags)
    gf->addRow("", fixBanding_);
    // what a render does with B.tif, C.tif ... of an earlier render in its output folder (placeOutputs)
    existingBox_ = new QComboBox;
    existingBox_->addItem("Replace them", "replace");
    existingBox_->addItem("Keep them, renamed with their time", "keep");
    existingBox_->setCurrentIndex(std::max(0, existingBox_->findData(existingMode_)));
    existingBox_->setToolTip("What happens to B.tif, C.tif ... when the same photos are rendered again.\n"
                             "Kept files are renamed like B_2026-11-28_09-45-12.tif.\n"
                             "Files of another stack are never replaced: that render gets its own folder inside the output folder.");
    connect(existingBox_, &QComboBox::currentIndexChanged, this, [this](int i) {
        existingMode_ = existingBox_->itemData(i).toString();
        appSettings().setValue("render/existing", existingMode_);
    });
    gf->addRow("Same stack rendered again", existingBox_);
    QCheckBox* upd = new QCheckBox("Check for updates when xLamina starts");
    upd->setChecked(autoUpdateAct_->isChecked());
    connect(upd, &QCheckBox::toggled, autoUpdateAct_, &QAction::setChecked);
    connect(autoUpdateAct_, &QAction::toggled, upd, &QCheckBox::setChecked);
    gf->addRow("Updates", upd);
    QPushButton* chk = new QPushButton("Check now…");
    connect(chk, &QPushButton::clicked, this, &MainWindow::checkForUpdates);
    gf->addRow("", chk);
    QCheckBox* dev = new QCheckBox("Developer controls: the Advanced group, the C and B radii, the extra outputs, the depth map");
    dev->setChecked(devAct_->isChecked());
    connect(dev, &QCheckBox::toggled, devAct_, &QAction::setChecked);
    connect(devAct_, &QAction::toggled, dev, &QCheckBox::setChecked);
    gf->addRow("Developer", dev);
    extraBox_ = new QWidget;
    {
        QGridLayout* eg = new QGridLayout(extraBox_);
        eg->setContentsMargins(0, 0, 0, 0);
        for (int i = kStdOutputs; i < kNumOutputs; ++i) {
            QCheckBox* b = new QCheckBox(kOutputs[i]);
            b->setToolTip(QString(kOutputHelp[i]) + (QStringList{"A", "B0", "CB"}.contains(kOutputs[i]) ? "\nChecked = in the Render panel. Unchecked = not offered, not rendered." : "\nChecked = in the Render panel and among the composite's methods. Unchecked = not offered, not rendered."));
            connect(b, &QCheckBox::toggled, this, [this, b](bool on) { setExtraOutput(b->text(), on); });
            eg->addWidget(b, (i - kStdOutputs) / 5, (i - kStdOutputs) % 5);
        }
    }
    gf->addRow("Extra outputs", extraBox_);
    showOutputBoxes();
    QPushButton* reset = new QPushButton("Reset all settings to the defaults");
    connect(reset, &QPushButton::clicked, this, &MainWindow::resetSettings);
    gf->addRow("", reset);
    tabs->addTab(gen, "General");

    // ---- Performance: the group built with the Render column, moved here
    QWidget* perfTab = new QWidget;
    QVBoxLayout* pv = new QVBoxLayout(perfTab);
    QLabel* pnote = new QLabel("Hardware settings. They change the speed, never the result: B and C are bit-identical across all of them. "
                               "Benchmark… tries them and applies the fastest.");
    pnote->setWordWrap(true);
    pv->addWidget(pnote);
    pv->addWidget(perfGroup_);
    pv->addStretch(1);
    tabs->addTab(perfTab, "Performance");

    // ---- System: read-only
    QWidget* sys = new QWidget;
    QFormLayout* sf = new QFormLayout(sys);
    sf->setFieldGrowthPolicy(QFormLayout::ExpandingFieldsGrow);
    auto ro = [](const QString& t) {
        QLabel* lb = new QLabel(t);
        lb->setTextInteractionFlags(Qt::TextSelectableByMouse);   // no word wrap: a wrapping label in a form row gets one line's height and clips the rest
        return lb;
    };
    sf->addRow("xLamina", ro(XLAMINA_VERSION));
    QStringList g;
    for (const GpuInfo& gi : gpus_) g << gi.label();
    sf->addRow("GPUs", ro(g.isEmpty() ? "no CUDA GPU found" : g.join("\n")));
    sf->addRow("Host", ro(hostSummary()));
    sf->addRow("Qt", ro(qVersion()));
    sf->addRow("Program folder", ro(QDir::toNativeSeparators(QCoreApplication::applicationDirPath())));
    sf->addRow("Settings file", ro(QDir::toNativeSeparators(appSettings().fileName())));
    tabs->addTab(sys, "System");

    QDialogButtonBox* bb = new QDialogButtonBox(QDialogButtonBox::Close);
    connect(bb, &QDialogButtonBox::rejected, d, &QDialog::hide);
    l->addWidget(bb);
    guardWheel(gen);   // the wheel over a setting changes it only once it was clicked
    tipsOnLabels(d);   // (built after the main window's)
    d->show();
}

// Help > Manual: manual\index.html beside the program (the release zip holds it), in the default browser; a build
// run from the source tree finds docs\manual instead
void MainWindow::openManual(const QString& section) {
    const QString app = QCoreApplication::applicationDirPath();
    for (const QString& p : {app + "/manual/index.html", app + "/../../docs/manual/index.html"}) {
        if (!QFileInfo::exists(p)) continue;
        QUrl url = QUrl::fromLocalFile(QFileInfo(p).canonicalFilePath());
        if (!section.isEmpty()) {
            // at a section: Windows drops the "#section" of a file it is asked to open, so the browser is given a
            // small page that leads on to it
            QUrl to = url;
            to.setFragment(section);
            QFile f(QDir(QDir::tempPath()).filePath("xlamina_manual.html"));
            if (f.open(QIODevice::WriteOnly | QIODevice::Truncate)) {
                f.write(QString("<!doctype html><meta charset=\"utf-8\"><meta http-equiv=\"refresh\" content=\"0; url=%1\"><a href=\"%1\">The xLamina manual</a>")
                            .arg(QString::fromLatin1(to.toEncoded())).toUtf8());
                f.close();
                url = QUrl::fromLocalFile(f.fileName());
            }
        }
        QDesktopServices::openUrl(url);
        note("The manual opens in the browser.", 4000);
        return;
    }
    QMessageBox::information(this, "xLamina", QString("The manual was not found: %1 is missing.\nIt comes with the release zip.")
                                                  .arg(QDir::toNativeSeparators(app + "/manual/index.html")));
}

// Help > Report a problem: one file on the Desktop with what is needed to look into a failure from elsewhere
// (diaglog.h): the last sessions' logs, this PC's details, the settings. No image data; the user's folder is not named.
void MainWindow::reportProblem() {
    QString folder = QStandardPaths::writableLocation(QStandardPaths::DesktopLocation);
    if (folder.isEmpty() || !QFileInfo(folder).isWritable()) folder = QDir::tempPath();
    QString note;
    if (result_) note = QString("last render: code %1, %2 frames, stage \"%3\", %4").arg(result_->rc).arg(result_->align.paths.size()).arg(result_->stage, result_->error);
    QString why;
    const QString p = DiagLog::makeReport(folder, note, &why);
    if (p.isEmpty()) { QMessageBox::warning(this, "xLamina", "The report could not be saved: " + why); return; }
    QProcess::startDetached(QDir(qEnvironmentVariable("SystemRoot", "C:/Windows")).filePath("explorer.exe"), {"/select,", QDir::toNativeSeparators(p)});
    QMessageBox::information(this, "Report a problem",
                             QString("Saved:\n%1\n\nIt holds the logs of this session and the two before it, this PC's details (Windows, processor, "
                                     "memory, graphics cards and driver) and xLamina's settings. It holds no images, and your user folder's name "
                                     "is replaced.\n\nSend that file, with a few words on what you did and what you saw, to the person who gave you xLamina, or "
                                     "attach it to an issue at github.com/toldxls/xLamina.").arg(QDir::toNativeSeparators(p)));
}

void MainWindow::about() {
    QMessageBox box(this);
    box.setWindowTitle("About xLamina");
    box.setIconPixmap(QPixmap(":/xlamina-128.png"));
    box.setTextFormat(Qt::RichText);
    box.setText(QString("<h3>xLamina %1</h3>"
                        "<p>Multi-GPU focus stacker for photomicroscopy.<br>"
                        "<a href=\"https://github.com/toldxls/xLamina\">github.com/toldxls/xLamina</a></p>"
                        "<p>Travis A. Olds, Ph.D.<br>"
                        "<a href=\"https://www.mindat.org/user-8894.html\">mindat.org/user-8894.html</a></p>"
                        "<p style=\"color:#888\">This machine's details: File &gt; Preferences &gt; System.</p>")
                    .arg(XLAMINA_VERSION));
    box.exec();
}

// ----------------------------------------------------------------------------- events

void MainWindow::dragEnterEvent(QDragEnterEvent* e) {
    if (e->mimeData()->hasUrls()) e->acceptProposedAction();
}

void MainWindow::dropEvent(QDropEvent* e) {
    // several folders dropped at once: a batch
    QStringList dirs;
    for (const QUrl& u : e->mimeData()->urls()) if (QFileInfo(u.toLocalFile()).isDir()) dirs << u.toLocalFile();
    if (dirs.size() > 1) { QTimer::singleShot(0, this, [this, dirs] { batchDialog(dirs); }); return; }
    {   // several image files (no folder among them): the stack is those files, not everything in their folder
        QStringList imgs;
        for (const QUrl& u : e->mimeData()->urls()) {
            const QFileInfo fi(u.toLocalFile());
            const QString x = fi.suffix().toLower();
            if (fi.isFile() && (x == "tif" || x == "tiff" || x == "jpg" || x == "jpeg")) imgs << fi.absoluteFilePath();
        }
        if (dirs.isEmpty() && imgs.size() > 1) { QTimer::singleShot(0, this, [this, imgs] { openFiles(imgs); }); return; }
    }
    for (const QUrl& u : e->mimeData()->urls()) {
        QString p = u.toLocalFile();
        QFileInfo fi(p);
        if (fi.isDir()) { QTimer::singleShot(0, this, [this, p] { openFolder(p); }); break; }   // after the drop has returned: openFolder may ask a question
        // a dropped image file: a comparison image when a result is on screen, otherwise its folder
        QString ext = fi.suffix().toLower();
        if (result_ && (ext == "tif" || ext == "tiff" || ext == "jpg" || ext == "jpeg" || ext == "png")) {
            TiffInfo info = tiff_probe(p.toStdWString());
            if (info.ok() && info.samples >= 3) { pendingCompare_ = fi.fileName(); comparePaths_[fi.fileName()] = p; compareLoader_.start({p}, 1 << 20); }
            else {
                QString why;
                QImage img = readImageViaWindows(p, &why);
                if (img.isNull()) QMessageBox::warning(this, "xLamina", QString("%1 could not be read:\n%2").arg(fi.fileName(), why));
                else {
                    comparePaths_[fi.fileName()] = p;
                    compare_[fi.fileName()] = img;
                    rebuildTabs();
                    for (int i = 0; i < tabs_->count(); ++i) if (tabs_->tabText(i) == fi.fileName()) tabs_->setCurrentIndex(i);
                    showOutput(tabs_->currentIndex());
                }
            }
            break;
        }
        // an image file: its folder is the stack. Anything else is not something xLamina opens
        if (ext == "tif" || ext == "tiff" || ext == "jpg" || ext == "jpeg") { const QString d = fi.absolutePath(); QTimer::singleShot(0, this, [this, d] { openFolder(d); }); break; }
        QMessageBox::information(this, "xLamina", QString("%1 is not a folder of frames.\n\nDrop a folder that holds the stack's TIFF or JPEG frames%2.")
                                                      .arg(fi.fileName(), ext == "zip" || ext == "7z" || ext == "rar" ? " (unpack the archive first)" : ""));
        break;
    }
}

void MainWindow::closeEvent(QCloseEvent* e) {
    if (worker_.running()) {
        if (QMessageBox::question(this, "xLamina", busyWhat() + ". Cancel it and quit?") != QMessageBox::Yes) { e->ignore(); return; }
        batchRunning_ = false;
        worker_.cancel();
        DiagLog::runEnd("closed by the user during the run");   // not a run that died: no notice at the next start
    }
    if (twoUp_ && twoUp_->stitching() && QMessageBox::question(this, "xLamina", "A panorama is being made. Cancel it and quit?") != QMessageBox::Yes) { e->ignore(); return; }
    // the two-up viewer asks about unsaved retouch strokes; "No" there keeps xLamina open
    if (twoUp_ && twoUp_->isVisible() && !twoUp_->close()) { e->ignore(); return; }
    saveSettings();
    e->accept();
}

// The loaders' threads end before the members go: the worker (the last member, so the first to go) owns the frame
// cache they read into, and a window closed while the thumbnails loaded left them writing into freed memory.
MainWindow::~MainWindow() {
    thumbs_.shutdown();
    frameLoader_.shutdown();
    compareLoader_.shutdown();
}
