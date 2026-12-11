#include <QApplication>
#include <QDialog>
#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QIcon>
#include <QTimer>

#include <QMessageBox>

#include "crashdump.h"
#include "diaglog.h"
#include "mainwindow.h"
#ifdef XLAMINA_TEST_HOOKS
#include "manualshots.h"
#endif
#include "prefs.h"
#include "updater.h"

// xLamina [FOLDER | FILE FILE ...] [--render] [--batch DIR DIR ...] [--report DIR]
// The developer aids below exist only in a build with XLAMINA_TEST_HOOKS (tools\build.cmd; a release is built without).
//   --batch   every argument after it is a folder: render them one after the other with the saved settings, then quit
//   --render  start a render of FOLDER at once
//   --render-in S       developer aid: start the render S seconds after opening (the thumbnails' cache fill first)
//   --shots   developer aid: save a grab of the window to DIR every S seconds (default 3) while a render runs
//   --bench   developer aid: run the benchmark unattended (on FOLDER, or the built-in sample with --sample),
//             write REPORT.txt and REPORT.txt.png, then quit
//   --self-update       developer aid: install the latest release without asking and restart
//   --updated-from V    passed by the updater to the new instance, which says so in the status bar
//   --manual DIR        developer aid: with --render, save the manual's screen grabs and rects.js to DIR, then quit
//                       (manualshots.h; tools\manual.cmd runs it off screen)
//   --report DIR        save the problem report (Help > Report a problem) into DIR and quit
//   --changelog FILE    developer aid: write the built-in list of changes (Help > What's new) to FILE and quit;
//                       a FILE ending in .png gets a picture of the window instead, made off screen
//   --regions SPEC --regions-out DIR   developer aid: after the render, mark these regions of B in the two-up viewer,
//                       press Refine, save grabs and the result into DIR, then quit (MainWindow::testRegions)
//   --sweep-test        developer aid: a sweep of two variants without the dialog (after the render, when one is asked
//                       for), off screen; what the main pane holds afterwards goes to the log, then quit
//   --zoom-test Z       developer aid: the main view at zoom Z (1 = 100 %) twelve seconds into a job
//   --hover FX,FY       developer aid: after the render, show the last tab and move a synthetic cursor to that
//                       fraction of the view (the depth map's note and highlight, for an unattended grab)
//   --auto-boxes LOG [--click "A;B"] [--quit-after S]   developer aid, off screen: every question and message box is
//                       written to LOG and answered (the first button named in --click, else its default); the
//                       program ends S seconds after its start, with the stage line written to the session's log
//   --check-test LOG    developer aid, off screen: Check frames and the steps named in XLAMINA_CHECK_STEPS, each
//                       outcome written to LOG (MainWindow::testCheck)
//   --crash-test KIND   developer aid: two seconds after the start the program fails in the named way (crashdump.h)
// An exception that reaches the event loop (a slot that ran out of memory converting a whole image, say) ended the
// program without a word. It is logged and said instead, and the window stays.
class App : public QApplication {
public:
    using QApplication::QApplication;
    bool notify(QObject* o, QEvent* e) override {
        try { return QApplication::notify(o, e); }
        catch (const std::bad_alloc&) { report("this PC ran out of memory (RAM)"); }
        catch (const std::exception& x) { report(QString::fromLocal8Bit(x.what())); }
        catch (...) { report("an unknown error"); }
        return false;
    }

private:
    void report(const QString& what) {
        DiagLog::write("unexpected error in the window: " + what);
        if (busy_) return;   // one box, not one per event
        busy_ = true;
        QMessageBox::warning(activeWindow(), "xLamina", "Something went wrong: " + what + ".\n\nxLamina keeps running, but it is safest to save your "
                                                        "work and restart it. Help > Report a problem saves the details to send.");
        busy_ = false;
    }
    bool busy_ = false;
};

int main(int argc, char** argv) {
    App app(argc, argv);
    app.setApplicationName("xLamina");
    app.setOrganizationName("xLamina");
    DiagLog::open();   // the session's log file, with the machine's details (diaglog.h)
    CrashDump::install(DiagLog::dir());   // from here on, an error that closes the program is written down (crashdump.h)
    Updater::removeLeftovers();                              // the files an update renamed aside
    QTimer::singleShot(5000, &Updater::removeLeftovers);     // again, once the replaced exe has surely exited
    QIcon icon;
    for (int s : {16, 24, 32, 48, 64, 128, 256}) icon.addFile(QString(":/xlamina-%1.png").arg(s), QSize(s, s));
    app.setWindowIcon(icon);
    applyTheme(appSettings().value("ui/theme", "dark").toString());
#ifdef XLAMINA_TEST_HOOKS
    for (int i = 1; i < argc; ++i)   // the unattended runs keep every window off the screen
        if (const QString a = QString::fromLocal8Bit(argv[i]); a == "--manual" || a == "--regions" || a == "--sweep-test" || a == "--auto-boxes" || a == "--check-test") { ManualShots::keepOffScreen(); break; }
#endif
    for (int i = 1; i + 1 < argc; ++i)
        if (QString::fromLocal8Bit(argv[i]) == "--report") {   // the report Help > Report a problem saves, into DIR, with no window
            QString why;
            const QString p = DiagLog::makeReport(QString::fromLocal8Bit(argv[i + 1]), "made with --report", &why);
            DiagLog::write(p.isEmpty() ? "report: " + why : "report saved: " + p);
            return p.isEmpty() ? 1 : 0;
        }
#ifdef XLAMINA_TEST_HOOKS
    for (int i = 1; i + 1 < argc; ++i)
        if (QString::fromLocal8Bit(argv[i]) == "--changelog") {
            const QString text = MainWindow::changelogText();
            if (QString::fromLocal8Bit(argv[i + 1]).endsWith(".png", Qt::CaseInsensitive)) {
                QDialog* d = MainWindow::whatsNewDialog(nullptr);
                d->setAttribute(Qt::WA_DontShowOnScreen);
                d->show();
                QCoreApplication::processEvents();
                const bool ok = d->grab().save(QString::fromLocal8Bit(argv[i + 1]));
                delete d;
                return ok && !text.isEmpty() ? 0 : 1;
            }
            QFile f(QString::fromLocal8Bit(argv[i + 1]));
            if (f.open(QIODevice::WriteOnly)) f.write(text.toUtf8());
            return text.isEmpty() ? 1 : 0;
        }
    // --align-test LEFT RIGHT OUT.txt: developer aid: where RIGHT lies in LEFT (the two-up viewer's Align), written to OUT
    for (int i = 1; i + 3 < argc; ++i)
        if (QString::fromLocal8Bit(argv[i]) == "--align-test") {
            QString why;
            const QImage l = readImageViaWindows(QString::fromLocal8Bit(argv[i + 1]), &why), r = readImageViaWindows(QString::fromLocal8Bit(argv[i + 2]), &why);
            double s = 1, m = 0;
            QPointF p;
            const bool ok = !l.isNull() && !r.isNull() && estimatePlacement(l, r, s, p, &m, (stackcore::test_env("XLAMINA_ALIGN_FIXED") != nullptr));
            QFile f(QString::fromLocal8Bit(argv[i + 3]));
            if (f.open(QIODevice::WriteOnly | QIODevice::Text))
                f.write(QString("ok %1\nleft %2 %3\nright %4 %5\nscale %6\npos %7 %8\nmatch %9\n%10\n").arg(ok).arg(l.width()).arg(l.height()).arg(r.width()).arg(r.height())
                            .arg(s, 0, 'f', 6).arg(p.x(), 0, 'f', 2).arg(p.y(), 0, 'f', 2).arg(m, 0, 'f', 4).arg(why).toUtf8());
            return ok ? 0 : 1;
        }
#endif
    MainWindow w;
    w.show();
    bool autoRender = false, sample = false, selfUpdate = false, sweepTest = false;
    QStringList batchDirs, positional;
    QString folder, shots, bench, updatedFrom, hover, manual, report, regions, regionsOut, autoBoxes, autoClick;
    double every = 3, renderIn = -1, zoomTest = 0, quitAfter = 0;
    QString checkTest, crashTest;
    for (int i = 1; i < argc; ++i) {
        QString a = QString::fromLocal8Bit(argv[i]);
        if (a == "--batch") { for (++i; i < argc; ++i) batchDirs << QString::fromLocal8Bit(argv[i]); break; }
        else if (a == "--render") autoRender = true;
        else if (a == "--updated-from" && i + 1 < argc) updatedFrom = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--report" && i + 1 < argc) report = QString::fromLocal8Bit(argv[++i]);
#ifdef XLAMINA_TEST_HOOKS
        else if (a == "--render-in" && i + 1 < argc) renderIn = atof(argv[++i]);
        else if (a == "--sample") sample = true;
        else if (a == "--sweep-test") sweepTest = true;
        else if (a == "--zoom-test" && i + 1 < argc) zoomTest = atof(argv[++i]);
        else if (a == "--check-test" && i + 1 < argc) checkTest = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--self-update") selfUpdate = true;
        else if (a == "--shots" && i + 1 < argc) shots = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--bench" && i + 1 < argc) bench = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--every" && i + 1 < argc) every = atof(argv[++i]);
        else if (a == "--hover" && i + 1 < argc) hover = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--manual" && i + 1 < argc) manual = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--regions" && i + 1 < argc) regions = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--regions-out" && i + 1 < argc) regionsOut = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--auto-boxes" && i + 1 < argc) autoBoxes = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--click" && i + 1 < argc) autoClick = QString::fromLocal8Bit(argv[++i]);
        else if (a == "--quit-after" && i + 1 < argc) quitAfter = atof(argv[++i]);
        else if (a == "--crash-test" && i + 1 < argc) crashTest = QString::fromLocal8Bit(argv[++i]);
#endif
        else { folder = a; positional << a; }
    }
#ifdef XLAMINA_TEST_HOOKS
    if (!crashTest.isEmpty()) QTimer::singleShot(2000, &app, [crashTest] { CrashDump::test(crashTest); });
    if (!autoBoxes.isEmpty()) {
        // every question and message box: its text and buttons to the file, then the first button named in --click
        // (texts separated by ';') or, failing that, its default button. A file window is closed. --quit-after ends the run.
        QTimer* bt = new QTimer(&app);
        const QStringList want = autoClick.split(';', Qt::SkipEmptyParts);
        QObject::connect(bt, &QTimer::timeout, &app, [autoBoxes, want] {
            QWidget* m = QApplication::activeModalWidget();
            if (!m) return;
            QFile f(autoBoxes);
            f.open(QIODevice::Append | QIODevice::Text);
            auto* box = qobject_cast<QMessageBox*>(m);
            if (!box) {
                f.write(QString("WINDOW \"%1\" closed\n").arg(m->windowTitle()).toUtf8());
                if (auto* d = qobject_cast<QDialog*>(m)) d->reject(); else m->close();
                return;
            }
            QStringList names;
            QAbstractButton* pick = nullptr;
            for (QAbstractButton* b : box->buttons()) {
                names << b->text();
                for (const QString& t : want) if (!pick && QString(b->text()).remove('&').compare(t, Qt::CaseInsensitive) == 0) pick = b;
            }
            if (!pick) pick = box->defaultButton();
            if (!pick && !box->buttons().isEmpty()) pick = box->buttons().first();
            f.write(QString("BOX: %1%2\n  buttons: %3 -> %4\n").arg(box->text(), box->informativeText().isEmpty() ? QString() : " | " + box->informativeText(), names.join(" / "),
                                                                  pick ? pick->text() : QString("none")).toUtf8());
            if (pick) pick->click();
        });
        bt->start(300);
    }
    if (quitAfter > 0) QTimer::singleShot((int)(quitAfter * 1000), &app, [&w] {
        DiagLog::write(QString("--quit-after: stage \"%1\"").arg(w.testStage()));
        if (!testEnv("XLAMINA_TEST_OUT").isEmpty()) {
            QFile f(testEnv("XLAMINA_TEST_OUT"));
            if (f.open(QIODevice::Append | QIODevice::Text)) f.write(("END: " + w.testStage() + "\n").toUtf8());
        }
        QCoreApplication::exit(0);
    });
    if (selfUpdate) QMetaObject::invokeMethod(&w, &MainWindow::selfUpdate, Qt::QueuedConnection);
#endif
    if (!updatedFrom.isEmpty()) w.notifyUpdated(updatedFrom);
    // a folder, or several image files (a stack of just those: files dropped onto the program's icon arrive this way)
    // (an error while they are read is one of this start, not the end of the program: the window opens empty)
    try {
        if (positional.size() > 1 && !QFileInfo(positional.first()).isDir()) w.openFiles(positional);
        else if (!folder.isEmpty()) { if (QFileInfo(folder).isDir()) w.openFolder(folder); else w.openFiles({folder}); }
    } catch (const std::exception& e) {
        DiagLog::write(QString("opening what the command line names failed: %1").arg(e.what()));
    } catch (...) {
        DiagLog::write("opening what the command line names failed");
    }
    if (autoRender) QMetaObject::invokeMethod(&w, "render", Qt::QueuedConnection);
    if (!batchDirs.isEmpty()) {
        QMetaObject::invokeMethod(&w, [&w, batchDirs] { w.startBatch(batchDirs); }, Qt::QueuedConnection);
        QTimer* bt = new QTimer(&w);   // quit when the queue has run out
        QObject::connect(bt, &QTimer::timeout, &w, [&w, bt] { if (!w.batchRunning()) { bt->stop(); QTimer::singleShot(1500, &w, &QWidget::close); } });
        QTimer::singleShot(1000, bt, [bt] { bt->start(500); });
    }
#ifdef XLAMINA_TEST_HOOKS
    if (renderIn >= 0) QTimer::singleShot((int)(renderIn * 1000), &w, &MainWindow::render);
    if (!bench.isEmpty()) QMetaObject::invokeMethod(&w, [&w, sample, bench] { w.autoBenchmark(sample, bench); }, Qt::QueuedConnection);
    if (!manual.isEmpty()) new ManualShots(w, manual);   // grabs for docs/manual, then quits (manualshots.h)
    if (!regions.isEmpty() && !regionsOut.isEmpty()) w.testRegions(regions, regionsOut);
    if (sweepTest) w.testSweep(autoRender || renderIn >= 0);
    if (zoomTest > 0) w.testZoom(zoomTest);
    if (!checkTest.isEmpty()) w.testCheck(checkTest);
    if (hover.contains(',')) {   // once the render is done, and again every 2 s (the window may still be laying out)
        const double fx = hover.section(',', 0, 0).toDouble(), fy = hover.section(',', 1, 1).toDouble();
        QTimer* ht = new QTimer(&w);
        QObject::connect(ht, &QTimer::timeout, &w, [&w, fx, fy] { if (!w.rendering()) w.probeHover(fx, fy); });
        ht->start(2000);
    }
    if (!shots.isEmpty()) {
        QDir().mkpath(shots);
        QTimer* t = new QTimer(&w);
        int* n = new int(0);
        QObject::connect(t, &QTimer::timeout, &w, [&w, shots, n] {
            w.grab().save(QString("%1/shot_%2.png").arg(shots).arg(++*n, 2, 10, QChar('0')));
            if (!w.rendering() && *n > 1) static_cast<QTimer*>(w.findChild<QTimer*>("shots"))->stop();
        });
        t->setObjectName("shots");
        t->start((int)(every * 1000));
    }
#endif
    return app.exec();
}
