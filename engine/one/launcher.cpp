// one/launcher.cpp - the one strata.exe: reads the model's GGUF header and enters the engine compiled for its shape.
//
// The kernels are compiled for fixed sizes, so each shape is a whole engine of its own.  All of them lie in this program: every shape is
// built with its own name for `namespace strata` (-DSTRATA_SHAPE, cmake/strata_shape.cmake) and its own name for main.
// Nothing of a shape runs before it is chosen: no thread, no GPU call, no output.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#ifdef _WIN32
#include <windows.h>
#include <share.h>
#endif

int strata_main_nano(int argc, char** argv);
int strata_main_q4_lite(int argc, char** argv);
int strata_main_flash_next(int argc, char** argv);

namespace {
struct Shape {
    const char* name;
    const char* arch;      // general.architecture
    uint32_t embd, layers; // <arch>.embedding_length, <arch>.block_count (0: not looked at)
    int (*run)(int, char**);
};
// The first one also runs what names no model (--version, --families, ...).
const Shape kShapes[] = {
    {"q4_lite", "qwen4exp", 2048, 40, strata_main_q4_lite},
    {"flash_next", "qwen4exp", 2560, 48, strata_main_flash_next},
    {"nano", "nemochonk", 0, 0, strata_main_nano},
};

struct File {
    FILE* f = nullptr;
    ~File() { if (f != nullptr) std::fclose(f); }
    bool get(void* p, size_t n) { return std::fread(p, 1, n, f) == n; }
    bool skip(uint64_t n) {
#ifdef _WIN32
        return _fseeki64(f, (long long) n, SEEK_CUR) == 0;
#else
        return fseeko(f, (off_t) n, SEEK_CUR) == 0;
#endif
    }
    /// A string of at most cap - 1 bytes; a longer one is cut (never one of the keys below).
    bool str(char* out, size_t cap) {
        uint64_t n = 0;
        if (!get(&n, 8) || n > (1u << 26)) return false;
        const size_t take = n < cap - 1 ? (size_t) n : cap - 1;
        if (!get(out, take)) return false;
        out[take] = 0;
        return skip(n - take);
    }
};

FILE* open_utf8(const char* path) {
#ifdef _WIN32
    wchar_t w[2048];
    // the manifest makes argv UTF-8 (cmake/strata-utf8.manifest)
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, path, -1, w, 2048) <= 0) return std::fopen(path, "rb");
    return _wfsopen(w, L"rb", _SH_DENYNO);
#else
    return std::fopen(path, "rb");
#endif
}

/// The file that holds the header: a model in parts (<name>-00002-of-00003.gguf) has it in the first one.
std::string header_file(const char* path) {
    std::string s = path;
    const size_t tail = sizeof("-00001-of-00001.gguf") - 1;
    if (s.size() <= tail) return s;
    const size_t at = s.size() - tail;
    auto digits = [&](size_t i) { for (size_t k = i; k < i + 5; ++k) if (s[k] < '0' || s[k] > '9') return false; return true; };
    if (s[at] == '-' && digits(at + 1) && s.compare(at + 6, 4, "-of-") == 0 && digits(at + 10) && s.compare(at + 15, 5, ".gguf") == 0)
        s.replace(at + 1, 5, "00001");
    return s;
}

struct Header { char arch[64] = {0}; uint32_t embd = 0, layers = 0; };

/// GGUF v2 / v3: the architecture and its two sizes.  False: not readable as GGUF.
bool read_header(const char* path, Header& h) {
    File f;
    f.f = open_utf8(path);
    if (f.f == nullptr) return false;
    char magic[4];
    uint32_t version = 0;
    uint64_t tensors = 0, kvs = 0;
    if (!f.get(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !f.get(&version, 4) || version < 2 || !f.get(&tensors, 8) || !f.get(&kvs, 8))
        return false;
    static const uint8_t size_of[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};   // 8: string, 9: array
    for (uint64_t i = 0; i < kvs; ++i) {
        char key[128];
        uint32_t type = 0;
        if (!f.str(key, sizeof key) || !f.get(&type, 4)) return false;
        if (type == 8) {
            char s[64];
            if (!f.str(s, sizeof s)) return false;
            if (std::strcmp(key, "general.architecture") == 0) std::memcpy(h.arch, s, sizeof s);
        } else if (type == 9) {
            uint32_t et = 0;
            uint64_t n = 0;
            if (!f.get(&et, 4) || !f.get(&n, 8)) return false;
            if (et == 8) {
                for (uint64_t k = 0; k < n; ++k) {
                    uint64_t len = 0;
                    if (!f.get(&len, 8) || len > (1u << 26) || !f.skip(len)) return false;
                }
            } else if (et < 13 && size_of[et] != 0 && n < (1ull << 40)) {
                if (!f.skip(n * size_of[et])) return false;
            } else return false;
        } else if (type < 13) {
            uint64_t v = 0;
            if (!f.get(&v, size_of[type])) return false;
            const size_t a = std::strlen(h.arch);   // general.architecture is the first key of every GGUF
            if (type == 4 && a > 0 && std::strncmp(key, h.arch, a) == 0) {
                if (std::strcmp(key + a, ".embedding_length") == 0) h.embd = (uint32_t) v;
                if (std::strcmp(key + a, ".block_count") == 0) h.layers = (uint32_t) v;
            }
        } else return false;
        if (h.arch[0] != 0 && h.embd != 0 && h.layers != 0) return true;   // before the tokenizer's long arrays
    }
    return h.arch[0] != 0;
}
}  // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    for (int i = 1; i + 1 < argc; ++i)
        if (std::strcmp(argv[i], "--native") == 0 || std::strcmp(argv[i], "--model") == 0) { model = argv[i + 1]; break; }
    const Shape* pick = &kShapes[0];
    if (const char* v = std::getenv("STRATA_SHAPE"); v != nullptr && v[0] != 0) {   // a model file the header does not tell apart
        pick = nullptr;
        for (const Shape& s : kShapes) if (std::strcmp(s.name, v) == 0) pick = &s;
        if (pick == nullptr) { std::fprintf(stderr, "strata: STRATA_SHAPE=%s is not in this program (q4_lite, flash_next, nano)\n", v); return 2; }
    } else if (model != nullptr) {
        Header h;
        if (!read_header(header_file(model).c_str(), h)) { std::fprintf(stderr, "strata: cannot read a GGUF header from %s\n", model); return 2; }
        pick = nullptr;
        for (const Shape& s : kShapes)
            if (std::strcmp(s.arch, h.arch) == 0 && (s.embd == 0 || s.embd == h.embd) && (s.layers == 0 || h.layers == 0 || s.layers <= h.layers)) { pick = &s; break; }
        if (pick == nullptr) {
            std::fprintf(stderr, "strata: no engine for this model in this program: architecture %s, width %u, %u blocks (%s)\n", h.arch, h.embd, h.layers, model);
            return 2;
        }
    }
    if (model != nullptr) std::fprintf(stderr, "strata: engine shape %s\n", pick->name);
    return pick->run(argc, argv);
}
