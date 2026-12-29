#pragma once

#include <QCheckBox>
#include <QColorSpace>
#include <QComboBox>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QElapsedTimer>
#include <QFormLayout>
#include <QGroupBox>
#include <QLabel>
#include <QLineEdit>
#include <QListWidget>
#include <QMainWindow>
#include <QMap>
#include <QMenu>
#include <QPlainTextEdit>
#include <QPointer>
#include <QProgressBar>
#include <QPushButton>
#include <QSet>
#include <QSpinBox>
#include <QSplitter>
#include <QTabBar>
#include <QTimer>
#include <QToolButton>

#include <memory>
#include <mutex>

#include "benchmark.h"
#include "compare.h"
#include "depthview.h"
#include "framegraph.h"
#include "imageview.h"
#include "prefs.h"
#include "sweepdialog.h"
#include "hwmon.h"
#include "updater.h"
#include "worker.h"

class QGridLayout;
class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;
    // only, when given, holds file names of the folder: the stack is those files and nothing else of the folder
    void openFolder(const QString& dir, const QStringList& only = {});
    void openFiles(const QStringList& paths);   // File > Open files, or several image files dropped: a stack of just these
    bool rendering() const { return worker_.running(); }
    void startBatch(const QStringList& dirs);   // render these folders one after the other (File > Batch render's Start)
    bool batchRunning() const { return batchRunning_; }
    void autoBenchmark(bool sample, const QString& reportPath);   // developer aid: run the benchmark unattended, quit when done
    void notifyUpdated(const QString& from);                      // the first start after an update: say so
    void selfUpdate();                                            // developer aid: update to the latest release without asking
    void probeHover(double fx, double fy);                        // developer aid: the last tab, and a mouse move at that fraction of the view
    // developer aid: once the render is done, mark these regions of B in the two-up viewer, press Refine, and save
    // grabs and the result into dir, then quit. spec: "x0,y0,x1,y1[,strength]" (a rectangle) or "x,y,x,y,x,y,..."
    // with an odd number of fields over six (an outline, strength last), image px, separated by ';'
    void testRegions(const QString& spec, const QString& dir);
    void testSweep(bool afterRender);   // developer aid (--sweep-test): a sweep of two variants without the dialog, then quit
    // developer aid (--check-test FILE): the steps in XLAMINA_CHECK_STEPS run one after the other, each when the job
    // before it has ended; every step's stage line, flags and B.tif's hash into FILE. Steps, separated by ';': check,
    // render, drop, tickall, untick,NAME..., cancel,MS (pressed MS into the next job), forget (the kept measurements dropped)
    void testCheck(const QString& file);
    void testZoom(double z);            // developer aid (--zoom-test Z): the main view at zoom Z some seconds into a job
    // developer aid (--quit-after): the stage line, the status bar, the frames ticked, the geometry report's first line
    QString testStage() const;
    static QString changelogText();           // CHANGELOG.md as built in (Help > What's new); empty when it is missing
    static QDialog* whatsNewDialog(QWidget* parent);   // the window Help > What's new shows (the caller runs and deletes it)

protected:
    void dragEnterEvent(QDragEnterEvent* e) override;
    void dropEvent(QDropEvent* e) override;
    void closeEvent(QCloseEvent* e) override;
    bool eventFilter(QObject* o, QEvent* e) override;   // the middle button on a comparison tab closes it

public slots:
    void render();
    void checkFrames();   // the alignment alone: the list's flags (shifted, soft, warped) without a render

private slots:
    void chooseFolder();
    void cancel();
    void saveCurrent();
    void addComparison();
    void twoUp();          // the two-up viewer with this render's outputs and the comparison images
    void retouch();        // the two-up viewer with retouching switched on (the centre buttons above the view)
    void openSweep();      // a sweep folder into the two-up viewer
    void runSweep();       // the sweep dialog, then the worker renders the variants and the viewer opens on them
    void makeComposite(std::shared_ptr<CompositeJobData> job);   // the two-up viewer's Make composite: its ticked images stacked again
    void refineRegions(std::shared_ptr<RegionJobData> job);   // the two-up viewer's Refine: regions of the render's B rendered again
    void openOutputFolder();
    void benchmark();
    void batch();          // File > Batch render: a queue of folders rendered one after the other
    void batchNext();      // open and render the queue's next folder, or finish
    void preferences();                        // File > Preferences: General, Performance, System
    void about();
    void whatsNew();                          // Help > What's new: the changes of each version (CHANGELOG.md, built in)
    // the dust map (dust.h): a white-background frame whose dust is taken out of every frame before stacking
    void chooseDustMap();                      // File > Set dust map
    bool setDustMap(const QString& path, bool quiet);   // read it and find its dust; an empty path drops it
    void reportProblem();                     // Help > Report a problem: the logs, the PC's details and the settings as one file
    void logRunStart(const QString& what, const stackcore::JobOptions& jo);   // the run's block in the session's log
    QString failureMessage(const JobResultData& d) const;                     // a failed job in words, with the next step
    void openManual(const QString& section = {});                         // Help > Manual (F1): manual\index.html beside the program, in the browser
    void checkForUpdates();                    // Help > Check for updates: the result in a box
    void showUpdate();                         // the dialog: what changed, Update and restart / Skip / Later
    void onUpdateAvailable(const ReleaseInfo& r);
    void resetSettings();
    void showFrame(int row);
    void showOutput(int tab);
    void stepOutput(int delta);
    void onProgress(QString stage, double fraction);
    void onPreview(QString name, QImage image);
    void onLiveView(int k, QImage image, QRect win, QSize full);
    void updateViewWindow();                   // the viewer's visible part, as fractions, for the engine's frame views
    void prepareLiveView();                    // before a run: the live view's buffer sized for this screen
    void restoreViewAfterJob();                // after a job that leaves no output to show: not the last live view
    void startSweep(const stackcore::JobOptions& jo, const std::vector<stackcore::SweepVariant>& vars, const QString& outDir);
    // the scale of what the viewers show, from the Field of view setting: `frac` is the share of a frame's width the
    // image on show stands for (1 = a whole frame, the crop's share for an output, 0 = not known)
    void setViewScale(double frac);
    void applyViewScale();
    void onThumbnail(int index, QImage image);
    void onFullFrame(int index, QImage image);
    void onComparison(int index, QImage image);
    void onLog(QString line);
    void onFinished(std::shared_ptr<JobResultData> data);
    void dropShifted();   // untick the frames whose shift from the previous frame is an outlier
    void dropSoft();      // untick the frames whose focus energy fell under their neighbours'
    void dropWarped();    // untick the frames whose rolling-shutter displacement is an outlier
    void frameGraph();    // Render > Frame graph: the flags' numbers against the shot number, and stacks compared
    void newGraphRun(const QString& source);   // a check or render finished: its numbers kept (one file per opened folder)
    void syncGraphTicks();                     // the graph's dropped dots follow the list's ticks
    void clearGraph();
    void frameMenu(const QPoint& pos);
    void tickAllFrames();
    void syncAllFramesBox();   // the master tick above the list mirrors the rows: all, none or some ticked
    void sortFrames(bool byTime);   // the list (= the stack order) by file name, or by the capture time (EXIF; file time when absent)
    void removeFrameRows(const QList<QListWidgetItem*>& rows);   // rows out of the list, and so out of the stack; the files stay on disk
    void removeSelectedFrames();
    void reverseFrames();
public:
    QString testFrameList(const QStringList& f);   // developer aid (--regions "fl,..."): the list's commands without a mouse
private slots:

private:
    friend class ManualShots;   // developer aid: the manual's screen grabs (manualshots.h)
    std::shared_ptr<const stackcore::DustFix> dust_;   // the dust map in use (null: none, or not read yet)
    QString dustPath_;
    QLabel* dustLabel_ = nullptr;              // the Render panel's Dust map row
    QToolButton* dustClear_ = nullptr;
    QToolButton* dustAdjust_ = nullptr;        // opens the dust map's window on the map in use
    float dustDarker_ = 0.03f;                 // the dust search's settings (DustDialog): darker than the surroundings by this share
    int dustMargin_ = 9;                       // ... and the correction's reach around a dust pixel, px
    void buildMenus();
    void buildUi();
    void loadSettings();
    void saveSettings();
    void updateRecent();
    static QStringList frameFilesIn(const QString& dir);   // the folder's TIFF, JPEG and raw files, by name
    void batchDialog(const QStringList& preset);           // the queue's dialog, with these folders already in it
    void batchSkip(const QString& why);                     // the current batch folder cannot be rendered: note it
    void batchFinish(bool cancelled);
    void resumeThumbnails();
    void warmCache();      // point the thumbnail loader at the frame cache (or away from it) for the open folder
    void setStage(const QString& text);   // the stage text, drawn inside the progress bar
    // the frame list's per-frame lines: the wobble (shift from the previous frame, alignment) and, when the render ran
    // pass 1, the sharpness (focus energy against the neighbours', StackOptions::Result::frame_energy); outliers flagged
    // rows: the rows A's frames are (null: the last render's, jobItems_). Without R the sharpness is the alignment's own
    // (AlignOut::sharp: Check frames)
    void framesUnusable(const JobResultData& d, const QList<QListWidgetItem*>& items, bool check);   // names, unticks and greys them
    void labelWobble(const stackcore::AlignOut& A, const stackcore::StackOptions::Result* R = nullptr, const QList<QListWidgetItem*>* rows = nullptr);
    void setBusy(bool busy);
    void setStatusGeometry(const JobResultData& d);
    void setTheme(const QString& theme);
    // developer controls (View menu, off by default): the Advanced group, the two radii and the extra outputs
    void setDeveloper(bool on);
    // the outputs on offer: B, C and CBn always, an extra one once it is ticked in Preferences (developer controls)
    bool outputOffered(int i) const;
    void setExtraOutput(const QString& name, bool on);
    void showOutputBoxes();
    std::vector<std::string> selectedOutputs() const;   // the ticked outputs that are on show
    bool buildJob(stackcore::JobOptions& jo, bool interactive);   // the job as the panel describes it; false when it cannot run
    PerfSettings perfFromUi() const;
    void perfToUi(const PerfSettings& p);
    void rebuildTabs();
    QImage outputImage(const QString& name);
    QImage forDisplay(QImage img) const;   // the frames' colour space -> sRGB
    // the depth map as a tab (developer controls): its colours (the bar under the tabs, shared with the two-up
    // viewer) and the frame under the cursor
    bool hasDepth() const;
    void setDepthStyle(const DepthStyle& st, bool fromTwoUp);
    void depthHover(int x, int y);
    void updateDepthHighlight();           // the frame under the cursor marked across what the view shows
    int hoverFrame_ = -1;                  // that frame, -1 = none
    // a layer kept on show: a click on the depth map holds the frame there, the arrow keys and PgUp / PgDn step
    // through the frames the map uses, Esc (or a click on the held layer) lets go
    int lockedFrame_ = -1;
    std::vector<char> depthHas_;           // frames the depth map uses at all, built with depthIdx_
    int shownFrame() const { return lockedFrame_ >= 0 ? lockedFrame_ : hoverFrame_; }
    void lockDepthFrame(int k);            // -1 = let go
    void stepDepthFrame(int delta);
    bool depthLayers() const;              // the depth tab of a finished render is on show
    bool highlightOn_ = false;
    std::vector<uint16_t> depthIdx_;       // the depth map rounded to frames, built when first needed
    DepthStyle depthStyle_;
    DepthBar* depthBar_ = nullptr;

    QString folder_;
    QStringList frames_;
    QStringList frameTimes_;   // per frame: the capture time from the file's EXIF ("YYYY:MM:DD HH:MM:SS[.sss]"), empty when none
    // rows carry the frame index (into frames_) in Qt::UserRole, -1 for files left out; the list order is
    // the stack order and a frame may be listed more than once, so jobs refer to rows, not frames
    QList<QListWidgetItem*> jobItems_;     // the rows of the current / last render, in stack order
    QList<QListWidgetItem*> checkRun_;     // the rows of the running Check frames; checkItems_ takes them when it succeeds
    QList<QListWidgetItem*> checkItems_;   // the rows of the running / last Check frames (the last render keeps jobItems_)
    QToolButton* checkBtn_ = nullptr;      // the toolbar's Check frames: filled while a ticked frame is unchecked, outlined after
    QToolButton* graphBtn_ = nullptr;      // Graph, beside it: shown once a check or render has measured the frames
    QAction* graphAct_ = nullptr;
    QPointer<framegraph::Window> graph_;
    framegraph::Run graphRun_;             // the numbers of the check or render that labelled the list last
    QList<QListWidgetItem*> graphItems_;   // its rows, one per point
    QString graphFile_;                    // the file this folder's measurements are kept in (one per opened folder)
    int graphSavedN_ = 0;                  // ... and how many frames it holds: a later run with fewer is shown, not kept
    QSet<QListWidgetItem*> labelled_;      // the rows the last check or render measured
    void updateCheckLook();
    QString busyWhat() const { return checking_ ? QStringLiteral("A check is running") : QStringLiteral("A render is running"); }
    bool checking_ = false;                // a Check frames job is running (the status line counts its rows)
    // what buildJob made of the list and the panel: the rows and the file tag become the job's (jobItems_, jobTag_)
    // only when a render or a sweep starts. A job that was built and not run (the sweep dialog cancelled, the
    // benchmark, a composite) left the last render's flags and labels pointing at other rows
    QList<QListWidgetItem*> builtItems_;
    // Undo for the list (Ctrl+Z): the rows in their order with their ticks, before each change. Whatever changed the
    // list (a drag, a sort, Remove, a tick, Drop shifted) is found by comparing after the event that did it, so no
    // command has to record itself. Rows taken out are parked, not deleted, until another folder is opened: Undo
    // puts the same rows back, and everything that points at rows stays valid.
    struct ListState {
        QList<QListWidgetItem*> rows;
        QList<int> ticks;
        bool operator==(const ListState& o) const { return rows == o.rows && ticks == o.ticks; }
    };
    QList<ListState> listUndo_, listRedo_;
    ListState listNow_;
    QList<QListWidgetItem*> parked_;
    QTimer listWatch_;
    bool listCommand_ = false;   // the change being recorded came from a command that says what it did (no note about dragging)
    QAction* undoList_ = nullptr;
    QAction* redoList_ = nullptr;
    ListState listState() const;
    void applyListState(const ListState& s);
    void listChanged();          // records the state before a change, when there was one
    void stepList(bool redo);
    void resetListHistory();     // another folder: nothing to undo, the parked rows deleted
    QString builtTag_;
    // where a job writes: files of the same photos are replaced (or kept under their own time: existingMode_ "keep"),
    // another stack's are left alone and the job gets a folder of its own beside them. Returns what to tell the user
    QString placeOutputs(stackcore::JobOptions& jo, const QString& base, bool sweep = false);
    QString existingMode_ = "replace";
    QPointer<QComboBox> existingBox_;      // its row in Preferences > General
    void syncDustRow();                    // the dust map's own row in the list, when it is a file of the open folder: grey, never stacked
    // the field of view belongs to a folder (its objective and camera): kept per folder, "unknown" for a folder
    // seen for the first time, with the value last used one click away
    void loadFolderFov();
    void updateFovLast();
    static QString fovKey(const QString& folder);
    QToolButton* fovLast_ = nullptr;
    double lastFov_ = 0;
    // which part of a frame the main view's image is, as fractions of the frame (a frame: all of it; an output: its
    // crop): the measured lines move with it
    void setMeasureSpace(const QRectF& s);
    QRectF measureSpace_;
    // opening another stack drops the render and the list as they are: true when nothing is lost by that, or the
    // user said to go on
    bool confirmLeaveStack();
    QList<QListWidgetItem*> shifted_;      // rows whose wobble (shift from the previous frame) is an outlier
    QList<QListWidgetItem*> soft_;         // rows whose focus energy fell under their neighbours' (blurred frames)
    QList<QListWidgetItem*> warped_;       // rows whose band-to-band displacement is an outlier (shaken during the readout)
    QString wobble_;                       // the wobble + sharpness summary line
    QAction* tickAll_ = nullptr;
    QAction* sortName_ = nullptr;
    QAction* sortTime_ = nullptr;
    QAction* dropShifted_ = nullptr;
    QAction* dropSoft_ = nullptr;
    QAction* dropWarped_ = nullptr;   // the rolling-shutter outliers (FINDINGS 51)
    QAction* checkAct_ = nullptr;     // Check frames
    QAction* saveAct_ = nullptr;
    QAction* openOutAct_ = nullptr;
    QAction* renderAct_ = nullptr;
    QAction* cancelAct_ = nullptr;
    QMenu* recentMenu_ = nullptr;
    QStringList recent_;
    // the batch queue (File > Batch render): folders still to render, the one in work, a line per folder done
    QStringList batchQueue_, batchLog_;
    QString batchCurrent_;
    int batchTotal_ = 0, batchDone_ = 0;
    bool batchRunning_ = false, batchSkipped_ = false;
    QElapsedTimer batchClock_;
    QAction* batchAct_ = nullptr;
    QString theme_ = "dark";
    bool developer_ = false;
    QAction* devAct_ = nullptr;
    QFormLayout* mainForm_ = nullptr;      // the Render panel's form (Smoothing and the radii rows)
    QColorSpace colorSpace_;               // the frames' ICC profile (invalid = assume sRGB)
    bool selecting_ = false;
    ImageView* liveView_ = nullptr;        // right pane while rendering
    QSplitter* split_ = nullptr;
    ThumbLoader thumbs_;
    QSet<int> thumbsDone_;                 // frames whose thumbnail has arrived (the loader pauses during a render)
    ThumbLoader frameLoader_;              // one frame at full resolution
    ThumbLoader compareLoader_;            // a comparison image (another stacker's output) at full resolution
    QString pendingCompare_;
    int pendingFrame_ = -1;
    QComboBox* liveRes_ = nullptr;
    QComboBox* interp_ = nullptr;      // the warp's resampling filter (Grid::interp)
    std::shared_ptr<JobResultData> result_;
    std::shared_ptr<JobResultData> check_;   // the last Check frames, while the list shows its flags (a render's labels take its place)
    QString jobTag_;                   // the running render's settings for file names (interpolation, smoothing, radii)
    QMap<QString, QImage> cache_;          // 8-bit versions of outputs and previews
    QMap<QString, QImage> compare_;        // comparison images by tab name; they survive renders
    QMap<QString, QString> comparePaths_;  // ... and the file each came from
    void feedCompare();                    // the render and the comparison images into the compare window
    QString current_;                      // name of the image on screen
    QElapsedTimer elapsed_;
    QTimer tick_;
    QString stageText_;
    QString progressStatus_;               // status-bar count for the per-frame stages ("Read 194 of 200 frames"), from the progress signal
    // the stage line of a running job: its stage and time, "Cancelling" in front once Cancel was pressed (the next
    // stage's name took the word's place), and what the job gave up to fit the memory behind it (Worker::notice)
    QString stageLine() const;
    QString jobNotice_;
    bool cancelling_ = false;
    // a status-bar message that a running job's progress lines leave alone for its time ("A render is running; ..."
    // was gone within a quarter of a second)
    void note(const QString& text, int ms = 6000);
    bool noteHeld() const { return noteClock_.isValid() && noteClock_.elapsed() < noteMs_; }
    QElapsedTimer noteClock_;
    int noteMs_ = 0;
    // what a finished render gave up to fit the memory, in words ("in 3 strips, at depth resolution 1/4") and as a
    // part of a file name ("_3strips_depth4"); both empty when it gave up nothing
    static QString fallbackWords(const stackcore::StackOptions::Result& R);
    static QString fallbackTag(const stackcore::StackOptions::Result& R);
    // the live view: the frame being processed is marked in the list (a tint, moved 4 times a second, never
    // the selection, which jumped about and ended on a random frame) and shown at most ~30 times a second
    QListWidgetItem* liveItem_ = nullptr;
    QListWidgetItem* markedItem_ = nullptr;
    QTimer listTick_;
    QElapsedTimer lastView_;
    QPointer<BenchmarkDialog> bench_;
    QPointer<CompareWindow> twoUp_;
    QList<GpuInfo> gpus_;
    // updates: checked against GitHub's latest release after the start (Help > Check for updates at start); a
    // newer one lights the toolbar button, whose dialog downloads and swaps the files in and restarts
    Updater updater_;
    ReleaseInfo update_;               // the newer release, once found
    QToolButton* updateBtn_ = nullptr;
    QAction* updateAct_ = nullptr;     // the button's place in the toolbar: a toolbar widget shows and hides through its action
    QAction* autoUpdateAct_ = nullptr;
    QPointer<QDialog> updateDlg_;
    QPointer<QDialog> prefsDlg_;       // File > Preferences, built once
    HwMonitor* hw_ = nullptr;          // the live hardware panel (bottom dock), raised when a render starts
    // the live view's window: what the viewer shows as fractions of the image, and the width the whole image is
    // drawn over, read by the engine's threads (under the mutex) to render each frame view on the screen's pixels
    std::mutex viewWinM_;
    QRectF viewFrac_{0, 0, 1, 1};
    double viewSpan_ = 1600;                   // in the screen's own pixels (a display scaled 150 % has 1.5 per unit)
    int lastLiveFrame_ = -1;                   // the folder's frame the live view showed last (restoreViewAfterJob)
    bool paneLive_ = false;                    // the main pane holds something a job put there for the moment: a live view or an output's small preview
    size_t viewMaxPx_ = 4000000;               // the largest live view the engine's buffers hold (set for each run)
    double viewFovFrac_ = 0;                   // the share of a frame's width the main view's image stands for
    double outFovFrac_ = 0;                    // ... and the outputs' (the crop), known once a pass or a render says
    int jobFrameW_ = 0;                        // the running job's frames' width, in pixels
    double jobScale_ = 1.0;                    // ... and its output scale (1 or 0.5)
    QAction* measureAct_ = nullptr;
    // the units of the measured lines and of the scale bar (ImageView::Unit), the same in every viewer: View > Measure
    // in / Scale bar in, the box beside Measure, a click on the scale bar; kept in the settings
    void setUnits(int measure, int bar);
    QList<QAction*> measureUnitActs_, barUnitActs_;
    QComboBox* measureUnitBox_ = nullptr;
    QDockWidget* hwDock_ = nullptr;
    QGroupBox* perfGroup_ = nullptr;   // the hardware settings, built with the Render column, shown in Preferences
    bool updateManual_ = false;        // the running check came from the menu: report its result either way

    ImageView* view_ = nullptr;
    QListWidget* frameList_ = nullptr;
    QDockWidget* framesDock_ = nullptr;
    QCheckBox* allFrames_ = nullptr;   // the master tick in line with the rows' ticks
    QTabBar* tabs_ = nullptr;
    QPlainTextEdit* log_ = nullptr;
    QProgressBar* progress_ = nullptr;
    QLabel* stage_ = nullptr;
    QLabel* status_ = nullptr;
    QLabel* geometry_ = nullptr;
    QToolButton* geoDetails_ = nullptr;   // the report with all its figures, or the short one
    QString geoBrief_, geoFull_;
    int geoShortHeight_ = 0;              // the panel's height before Details made it grow
    void showGeometry();
    QPushButton* renderBtn_ = nullptr;
    QPushButton* cancelBtn_ = nullptr;
    QToolButton* saveBtn_ = nullptr;           // in the row above the view, beside Compare and Retouch
    QComboBox* scale_ = nullptr;
    QComboBox* ref_ = nullptr;
    QCheckBox* lockScale_ = nullptr;
    QCheckBox* fixRs_ = nullptr;        // correct the rolling-shutter warp in every warp (FINDINGS 51)
    QCheckBox* fixBanding_ = nullptr;   // correct the LED flicker's row banding
    QDoubleSpinBox* fov_ = nullptr;
    QDoubleSpinBox* smoothing_ = nullptr;
    QDoubleSpinBox* softCutoff_ = nullptr;   // Preferences > General: the soft-frame flag's cutoff (FINDINGS 49)
    QDoubleSpinBox* cradius_ = nullptr;
    QDoubleSpinBox* bradius_ = nullptr;
    QLineEdit* outDir_ = nullptr;
    QMap<QString, QCheckBox*> outputs_;
    QGridLayout* outputGrid_ = nullptr;
    QStringList extraOutputs_;             // the extra outputs ticked in Preferences
    QPointer<QWidget> extraBox_;           // their boxes there, once Preferences was opened
    // performance
    QList<QCheckBox*> gpuBoxes_;
    QSpinBox* streams_ = nullptr;
    QSpinBox* readers_ = nullptr;
    QSpinBox* pairThreads_ = nullptr;
    QCheckBox* cacheFrames_ = nullptr;
    // advanced depth / composition tuning (the validated defaults unless the group is ticked)
    QGroupBox* advanced_ = nullptr;
    QComboBox* depthRes_ = nullptr;
    QDoubleSpinBox* focusRadius_ = nullptr;
    QDoubleSpinBox* focusPower_ = nullptr;
    QDoubleSpinBox* depthFmPx_ = nullptr;
    QDoubleSpinBox* volAggPx_ = nullptr;
    QSpinBox* refineR_ = nullptr;
    QDoubleSpinBox* refineFmPx_ = nullptr;
    QDoubleSpinBox* softPx_ = nullptr;
    QCheckBox* glowGuard_ = nullptr;    // B: featureless background beside a bright edge takes no frame with that edge's blur on it (StackOptions::glow_guard)
    QDoubleSpinBox* haloPrior_ = nullptr;
    QDoubleSpinBox* darkPrior_ = nullptr;
    QDoubleSpinBox* darkReach_ = nullptr;
    QDoubleSpinBox* flatBlur_ = nullptr;
    QCheckBox* endClaim_ = nullptr;     // out-of-focus surroundings take the end frame nearest to focus (StackOptions::end_claim)
    Worker worker_;
};
