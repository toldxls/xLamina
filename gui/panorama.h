// A panorama of tiles: images of neighbouring parts of one specimen, each overlapping the next, joined into one.
// Made for tiles shot through a microscope with the specimen moved sideways between them: the tiles are only
// shifted against each other, never scaled, turned or bent.
#pragma once
#include <QPointF>
#include <QString>
#include <QStringList>
#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

struct PanoTile {
    std::vector<uint16_t> px;   // RGB, 16 bits, w * h * 3
    int w = 0, h = 0;
    QString name;
};

struct PanoLink {
    int a = 0, b = 0;        // tile b sits at tile a's place + (dx, dy), in px
    double dx = 0, dy = 0;
    double match = 0;        // the correlation of the two tiles' structure where they overlap
    double share = 0;        // the overlap as a share of a tile
    bool used = false;       // (a link the other links contradict is left out)
};

struct PanoResult {
    bool ok = false;
    bool cancelled = false;
    QString why;                    // when it is not
    int w = 0, h = 0;
    std::vector<float> rgb;         // 0 .. 1, w * h * 3
    std::vector<QPointF> pos;       // each tile's top left corner in the panorama (before the crop: see crop)
    std::vector<char> placed;       // tiles no other tile overlaps recognisably are left out
    std::vector<double> gain;       // the brightness each tile was multiplied by
    double corner = 1.0;            // the tiles' corners against their centres, when the overlaps showed a falloff (it is evened out); 1 = none found
    bool falloffTried = false;      // (it takes tiles of one size, in rows and columns)
    double fitPlain = 0, fitFalloff = 0;   // what the overlaps still differ by (rms of log brightness) without and with the falloff
    double cornerFound = 1, cornerHalf0 = 1, cornerHalf1 = 1;   // the falloff as fitted from all overlaps and from each half of them (taken when the halves agree)
    std::vector<PanoLink> links;
    QStringList weak;               // the seams to look at: tiles whose best match is a poor one
    int cropX = 0, cropY = 0;       // what was cut off at the left and the top (the ragged border)
    double seconds = 0;
    QString summary(const std::vector<PanoTile>& tiles) const;
};

// `progress` hears what is being done, from any thread; `cancel` set ends it at the next step (ok = false, cancelled = true). Throws
// std::bad_alloc when the memory does not suffice.
PanoResult stitchTiles(const std::vector<PanoTile>& tiles, const std::function<void(const QString&)>& progress = {}, const std::atomic<bool>* cancel = nullptr);
