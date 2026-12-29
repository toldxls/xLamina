// Which photos an output folder's files were made from, and so where a render may write.
//
// Outputs have the same names for every render (B.tif, C.tif). A render of the same photos with other settings may
// take their place; a render of other photos may not, and a folder of a day's shooting holds many stacks. report.json
// therefore names the photos each file was made from ("made_from"), and a render looks there first.
#pragma once
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace stackcore {

// One photo, known by its file name (without the extension) and the
// time it was taken. A name alone is not enough: cameras start counting again. Without a capture time in the file, the
// file's own time stands in for it (JPEG frames, whose capture time is not read).
struct SourceFrame {
    std::string name;        // lower case, no extension
    std::string taken;       // TiffInfo::datetime; empty = the file has none
    int64_t modified = 0;    // the file's last write, in seconds
    bool operator==(const SourceFrame& o) const {
        return name == o.name && (!taken.empty() && !o.taken.empty() ? taken == o.taken : taken.empty() && o.taken.empty() && modified && modified == o.modified);
    }
};

std::vector<SourceFrame> source_frames(const std::vector<std::filesystem::path>& paths);   // (reads each file's header)

// The photos some of a folder's files were made from. The first entry of a folder's list is the render the folder
// began with ("*" among its files): kept when its files are gone, so that a folder cannot wander from one stack to
// another over renders that share half their frames with the one before.
struct FileSource {
    std::vector<std::string> files;     // B.tif, C.tif ...; sweep.json stands for a sweep and all of its variants
    std::vector<SourceFrame> frames;
};

// The list after a render of `frames` has written `files` into a folder whose list was `before`.
std::vector<FileSource> add_source(std::vector<FileSource> before, const std::vector<std::string>& files, const std::vector<SourceFrame>& frames);

// Its entry in report.json (`folder`: the folder's own name, so that files moved elsewhere are not taken for the ones
// a render may replace), and what a report holds of it (empty: a report without one, or no report).
std::string made_from_json(const std::string& folder, const std::vector<FileSource>& v);
std::vector<FileSource> read_made_from(const std::filesystem::path& report, std::string* folder = nullptr);

// Whether a render of these photos is of the stack another was made from: they share more than half of the smaller of
// the two. When the earlier one is the smaller by more than half (a try with every third frame, then all of them) its
// frames must lie all along the render's: a stack among the whole day's frames does not.
bool same_stack(const std::vector<SourceFrame>& render, const std::vector<SourceFrame>& earlier);

struct OutputPlace {
    std::filesystem::path dir;          // where the render writes
    std::vector<FileSource> before;     // the list of the files already there; empty = a new place
    bool same = false;                  // files of the same stack are there, and are replaced
    bool aside = false;                 // `base` holds another stack's files, so `dir` is a folder inside it
};

// The place for a render (or a sweep) of `paths` whose folder would be `base`: base when it holds no outputs, or this
// stack's; else the folder inside it that an earlier render of this stack made; else a new one there, named after the
// frames. Whenever it cannot be shown that every output in a folder is of this stack, they count as another's: the
// mistake to expect is a folder too many, never a lost file. Creates nothing.
OutputPlace output_place(const std::filesystem::path& base, const std::vector<std::filesystem::path>& paths, bool sweep = false);

}  // namespace stackcore
