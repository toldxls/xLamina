#include "stackcore/sources.h"

#include "stackcore/tiff.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>

namespace fs = std::filesystem;

namespace stackcore {

namespace {

const char* kOutputNames[] = {"A.tif", "B.tif", "B0.tif", "C.tif", "CB.tif", "Cn.tif", "CBn.tif", "Cx.tif", "Cd.tif", "Cg.tif", "Cg2.tif", "H.tif"};
const char* kSweep = "sweep.json";

std::string lower(std::string s) {
    for (char& c : s) if (c >= 'A' && c <= 'Z') c = (char)(c - 'A' + 'a');
    return s;
}

// plain text for the report: what would need escaping there is replaced, here and so on both sides of a comparison
std::string plain(std::string s) {
    for (char& c : s) if ((unsigned char)c < 32 || c == '"' || c == '\\') c = '_';
    return s;
}

int64_t file_seconds(const fs::path& p) {   // 0 = no such file
    std::error_code ec;
    const auto t = fs::last_write_time(p, ec);
    return ec ? 0 : (int64_t)std::chrono::duration_cast<std::chrono::seconds>(t.time_since_epoch()).count();
}

bool is_there(const fs::path& p) { std::error_code ec; return fs::exists(p, ec) || ec; }   // (cannot tell = there)

std::string read_text(const fs::path& p) {
    std::error_code ec;
    const auto n = fs::file_size(p, ec);
    if (ec || n > 64u * 1024 * 1024) return {};
    std::ifstream f(p, std::ios::binary);
    std::stringstream s;
    s << f.rdbuf();
    return s.str();
}

// "key": "text" or "key": number in one line of the report
std::string field(const std::string& line, const std::string& key) {
    size_t p = line.find("\"" + key + "\": ");
    if (p == std::string::npos) return {};
    p += key.size() + 4;
    if (p < line.size() && line[p] == '"') {
        const size_t e = line.find('"', p + 1);
        return e == std::string::npos ? std::string() : line.substr(p + 1, e - p - 1);
    }
    return line.substr(p, line.find_first_of(",}", p) - p);
}

bool any_output(const fs::path& d) { return std::any_of(std::begin(kOutputNames), std::end(kOutputNames), [&](const char* n) { return is_there(d / n); }); }

// folders inside d that hold outputs but no report: a sweep's variants (and composites)
bool any_variant(const fs::path& d) {
    std::error_code ec;
    for (fs::directory_iterator it(d, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (it->is_directory(e2) && any_output(it->path()) && !is_there(it->path() / "report.json")) return true;
    }
    return false;
}

bool holds_files(const fs::path& d) { return any_output(d) || is_there(d / kSweep) || any_variant(d); }

std::string path_key(const fs::path& p) {
    std::error_code ec;
    const fs::path a = fs::absolute(p, ec);
    return lower((ec ? p : a).lexically_normal().generic_string());
}

// A folder written before reports named the photos: list.txt has the last render's frames as paths. A frame counts when
// its file has not been written since. An output much older than the list is from a render the list says nothing of
// (perhaps another stack's), and then the folder shows nothing.
std::vector<SourceFrame> older_folder(const fs::path& dir, const std::vector<fs::path>& paths, const std::vector<SourceFrame>& now, bool sweep) {
    const fs::path list = dir / "list.txt";
    const int64_t when = file_seconds(list);
    if (!when) return {};
    auto old = [&](const fs::path& p) { const int64_t t = file_seconds(p); return t && t < when - 120; };
    for (auto n : kOutputNames) if (old(dir / n)) return {};
    if (sweep) {   // (the variants' folders; a render's folder may hold older composites)
        std::error_code ec;
        for (fs::directory_iterator it(dir, ec), end; !ec && it != end; it.increment(ec)) for (auto n : kOutputNames) if (old(it->path() / n)) return {};
    }
    std::map<std::string, size_t> here;
    for (size_t i = 0; i < paths.size(); ++i) here.emplace(path_key(paths[i]), i);
    std::vector<SourceFrame> out;
    std::istringstream in(read_text(list));
    for (std::string line; std::getline(in, line);) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        for (int k = 0; k < 4 && !line.empty(); ++k) {   // the transform's four numbers (a path may hold spaces)
            const size_t p = line.find_last_of(' ');
            line.resize(p == std::string::npos ? 0 : p);
        }
        if (line.empty()) continue;
        const auto it = here.find(path_key(fs::path(line)));
        if (it != here.end() && now[it->second].modified && now[it->second].modified <= when) out.push_back(now[it->second]);
        else out.push_back({plain("?" + line), "", 0});   // a frame of that render which is not one of these
    }
    return out;
}

// IMG_0412-0498: the first and the last frame, the part of the name they share said once
std::string stack_name(const std::vector<fs::path>& paths) {
    if (paths.empty()) return "stack";
    const std::wstring a = paths.front().stem().wstring(), b = paths.back().stem().wstring();
    size_t p = 0;
    while (p < a.size() && p < b.size() && a[p] == b[p]) ++p;
    while (p > 0 && a[p - 1] >= L'0' && a[p - 1] <= L'9') --p;   // whole numbers
    auto cut = [](std::wstring s) {   // (not inside a character of two units)
        if (s.size() > 48) s.resize(s[47] >= 0xD800 && s[47] <= 0xDBFF ? 47 : 48);
        return s;
    };
    if (p > 0 && a[p - 1] >= 0xD800 && a[p - 1] <= 0xDBFF) --p;
    std::wstring n = a == b ? cut(a) : cut(a) + L"-" + cut(b.substr(p));
    while (!n.empty() && (n.back() == L' ' || n.back() == L'.')) n.pop_back();
    return fs::path(n).string();
}

}  // namespace

std::vector<SourceFrame> source_frames(const std::vector<fs::path>& paths) {
    std::vector<SourceFrame> out;
    out.reserve(paths.size());
    for (auto& p : paths) out.push_back({plain(lower(p.stem().string())), plain(tiff_probe(p).datetime), file_seconds(p)});
    return out;
}

std::vector<FileSource> add_source(std::vector<FileSource> v, const std::vector<std::string>& files, const std::vector<SourceFrame>& frames) {
    for (FileSource& f : v) f.files.erase(std::remove_if(f.files.begin(), f.files.end(), [&](const std::string& n) { return std::find(files.begin(), files.end(), n) != files.end(); }), f.files.end());
    if (v.empty()) v.push_back({{"*"}, frames});
    auto it = std::find_if(v.begin(), v.end(), [&](const FileSource& f) { return f.frames == frames; });
    if (it == v.end()) it = v.insert(v.end(), FileSource{{}, frames});
    it->files.insert(it->files.end(), files.begin(), files.end());
    v.erase(std::remove_if(v.begin(), v.end(), [](const FileSource& f) { return f.files.empty(); }), v.end());
    return v;
}

std::string made_from_json(const std::string& folder, const std::vector<FileSource>& v) {
    std::string s = "\"folder\": \"" + plain(folder) + "\",\n \"made_from\": [\n";
    for (size_t k = 0; k < v.size(); ++k) {
        s += "  {\"files\": \"";
        for (size_t i = 0; i < v[k].files.size(); ++i) s += (i ? " " : "") + v[k].files[i];
        s += "\", \"frames\": [\n";
        const auto& f = v[k].frames;
        for (size_t i = 0; i < f.size(); ++i)
            s += "   {\"name\": \"" + f[i].name + "\", \"taken\": \"" + f[i].taken + "\", \"modified\": " + std::to_string(f[i].modified) + (i + 1 < f.size() ? "},\n" : "}\n");
        s += k + 1 < v.size() ? "  ]},\n" : "  ]}\n";
    }
    return s + " ]";
}

std::vector<FileSource> read_made_from(const fs::path& report, std::string* folder) {
    const std::string js = read_text(report);
    const size_t p = js.find(" \"made_from\": [");
    if (p == std::string::npos) return {};
    if (folder) {
        const size_t q = js.rfind(" \"folder\": ", p);
        if (q != std::string::npos) *folder = field(js.substr(q, p - q), "folder");
    }
    std::vector<FileSource> out;
    std::istringstream in(js.substr(p));
    std::string line;
    std::getline(in, line);
    while (std::getline(in, line) && line.rfind(" ]", 0) != 0) {
        if (line.find("\"files\": ") != std::string::npos) {
            out.emplace_back();
            std::istringstream names(field(line, "files"));
            for (std::string n; names >> n;) out.back().files.push_back(n);
        } else if (!out.empty()) {
            SourceFrame f{field(line, "name"), field(line, "taken"), std::strtoll(field(line, "modified").c_str(), nullptr, 10)};
            if (!f.name.empty()) out.back().frames.push_back(std::move(f));
        }
    }
    return out;
}

bool same_stack(const std::vector<SourceFrame>& render, const std::vector<SourceFrame>& earlier) {
    std::multimap<std::string, const SourceFrame*> by;
    for (auto& f : earlier) by.emplace(f.name, &f);
    size_t n = 0, first = 0, last = 0;
    for (size_t i = 0; i < render.size(); ++i) {
        const auto r = by.equal_range(render[i].name);
        if (!std::any_of(r.first, r.second, [&](const auto& e) { return *e.second == render[i]; })) continue;
        if (!n++) first = i;
        last = i;
    }
    if (2 * n <= std::min(render.size(), earlier.size())) return false;
    return 2 * n > render.size() || 2 * (last - first + 1) > render.size() + render.size() / 5;
}

OutputPlace output_place(const fs::path& base, const std::vector<fs::path>& paths, bool sweep) {
    if (!holds_files(base)) return {base, {}, false, false};
    const std::vector<SourceFrame> now = source_frames(paths);
    // every output there is of this stack: the list names each, and each entry is of these photos
    auto ours = [&](const fs::path& d, const std::vector<FileSource>& v) {
        if (v.empty()) return false;
        auto named = [&](const std::string& n) { return std::any_of(v.begin(), v.end(), [&](const FileSource& f) { return std::find(f.files.begin(), f.files.end(), n) != f.files.end(); }); };
        for (auto n : kOutputNames) if (is_there(d / n) && !named(n)) return false;
        if (is_there(d / kSweep) && !named(kSweep)) return false;
        return std::all_of(v.begin(), v.end(), [&](const FileSource& f) { return same_stack(now, f.frames); });
    };
    std::vector<FileSource> v = read_made_from(base / "report.json");
    if (v.empty()) {   // written by 1.6.0 or before, or by the command line
        const std::vector<SourceFrame> f = older_folder(base, paths, now, sweep);
        if (!f.empty()) {
            std::vector<std::string> files{"*", kSweep};
            files.insert(files.end(), std::begin(kOutputNames), std::end(kOutputNames));
            v = {{files, f}};
        }
    }
    if (ours(base, v)) return {base, std::move(v), true, false};
    std::error_code ec;
    for (fs::directory_iterator it(base, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code e2;
        if (!it->is_directory(e2)) continue;
        std::string name;
        v = read_made_from(it->path() / "report.json", &name);
        // (only a folder a render made: files moved into another folder were put aside to be kept)
        if (v.empty() || name != plain(it->path().filename().string()) || !holds_files(it->path())) continue;
        if (ours(it->path(), v)) return {it->path(), std::move(v), true, true};
    }
    const std::string n = stack_name(paths);
    fs::path d = base / n;
    for (int i = 2; i < 1000 && is_there(d) && (holds_files(d) || !fs::is_directory(d, ec)); ++i) d = base / (n + " (" + std::to_string(i) + ")");
    return {d, {}, false, true};
}

}  // namespace stackcore
