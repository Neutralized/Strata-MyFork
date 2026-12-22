// tests/nano/nano_cpu_rows_data.hpp - inputs of the CPU row test and benchmark: experts of a GGUF (read-only) and activations.
#pragma once
#include "strata/kernels/cpu/native_expert.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <string>
#include <vector>

namespace nano_rows {
constexpr int kH = 768, kI = 4096;   // Nano's expert: latent 768, ff 4096
constexpr size_t kBlk = strata::kernels::cpu::kMxfp4BlockBytes;
constexpr size_t kUpRow = kH / 32 * kBlk, kDownRow = kI / 32 * kBlk, kUp = kUpRow * kI, kDown = kDownRow * kH;

inline strata::kernels::cpu::NativeFmt fmt() {   // what native_fmt gives for Nano
    strata::kernels::cpu::NativeFmt f;
    f.gu_type = f.d_type = strata::kernels::cpu::kMxfp4Type;
    f.gu_act = f.d_act = strata::kernels::cpu::kNativeActF32;
    f.n_embd = kH; f.n_ff = kI;
    f.gu_row = kUpRow; f.d_row = kDownRow;
    f.up_off = 0; f.down_off = kUp;
    f.bytes = kUp + kDown;
    f.act_bytes = kH * 4; f.h_bytes = kI * 4;
    f.h_f32 = true;
    return f;
}

/// kind 0 normal, 1 log-normal, 2 spiky, 3 normal rounded to bf16, 4 any finite float, 5 as 0 with NaN and infinities
inline void fill_x(float* x, int kind, std::mt19937& g, int n = kH) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (int i = 0; i < n; ++i) {
        float v = nd(g);
        if (kind == 1) v = std::exp(3 * v) * (g() & 1 ? 1.0f : -1.0f);
        else if (kind == 2) v *= g() % 64 == 0 ? 100.0f : 1.0f;
        else if (kind == 3) { uint32_t u; std::memcpy(&u, &v, 4); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; std::memcpy(&v, &u, 4); }
        else if (kind == 4) { uint32_t u; do u = (uint32_t) g(); while ((u & 0x7F800000u) == 0x7F800000u); std::memcpy(&v, &u, 4); if (g() % 8 == 0) v = -0.0f; }
        else if (kind == 5 && g() % 200 == 0) v = g() & 1 ? std::numeric_limits<float>::quiet_NaN() : (g() & 1 ? 1.0f : -1.0f) * std::numeric_limits<float>::infinity();
        x[i] = v;
    }
}

struct Gguf {   // tensor name -> file position of its data, type
    std::FILE* f = nullptr;
    std::map<std::string, std::pair<uint64_t, uint32_t>> at;
    ~Gguf() { if (f) std::fclose(f); }
    bool seek(uint64_t p) {
#if defined(_WIN32)
        return _fseeki64(f, (long long) p, SEEK_SET) == 0;
#else
        return fseeko(f, (off_t) p, SEEK_SET) == 0;
#endif
    }
    bool open(const char* path, std::string& err) {
        f = std::fopen(path, "rb");
        if (!f) { err = "cannot be opened"; return false; }
        std::vector<uint8_t> h((size_t) 64 << 20);
        h.resize(std::fread(h.data(), 1, h.size(), f));
        size_t p = 0;
        bool ok = true;
        auto get = [&](auto v) { if (p + sizeof v > h.size()) { ok = false; return decltype(v){}; } std::memcpy(&v, &h[p], sizeof v); p += sizeof v; return v; };
        auto str = [&] { const uint64_t n = get(uint64_t{}); if (!ok || n > h.size() - p) { ok = false; return std::string(); } std::string s((const char*) &h[p], (size_t) n); p += (size_t) n; return s; };
        static const int size[13] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (get(uint32_t{}) != 0x46554747u) { err = "not a GGUF"; return false; }
        get(uint32_t{});
        const uint64_t nt = get(uint64_t{}), nk = get(uint64_t{});
        uint64_t align = 32;
        for (uint64_t k = 0; ok && k < nk; ++k) {
            const std::string key = str();
            uint32_t ty = get(uint32_t{});
            uint64_t n = 1;
            if (ty == 9) { ty = get(uint32_t{}); n = get(uint64_t{}); }
            if (ty > 12 || ty == 9) { ok = false; break; }
            if (ty == 8) for (uint64_t i = 0; ok && i < n; ++i) str();
            else { if (key == "general.alignment" && ty == 4) { uint32_t a = 0; std::memcpy(&a, &h[p], 4); align = a; } p += (size_t) n * (size_t) size[ty]; }
        }
        for (uint64_t t = 0; ok && t < nt; ++t) {
            const std::string name = str();
            const uint32_t nd = get(uint32_t{});
            for (uint32_t d = 0; ok && d < nd; ++d) get(uint64_t{});
            const uint32_t ty = get(uint32_t{});
            at[name] = {get(uint64_t{}), ty};
        }
        if (!ok) { err = "header not understood"; return false; }
        const uint64_t base = (p + align - 1) / align * align;
        for (auto& [n, a] : at) a.first += base;
        return true;
    }
    /// expert e of layer l as the engine's blob [up rows | down rows]
    bool expert(int l, int e, uint8_t* dst) {
        const std::string b = "blk." + std::to_string(l) + ".ffn_";
        const auto u = at.find(b + "up_exps.weight"), d = at.find(b + "down_exps.weight");
        return u != at.end() && d != at.end() && u->second.second == 39 && d->second.second == 39 && seek(u->second.first + (uint64_t) e * kUp) &&
               std::fread(dst, 1, kUp, f) == kUp && seek(d->second.first + (uint64_t) e * kDown) && std::fread(dst + kUp, 1, kDown, f) == kDown;
    }
    std::vector<int> layers() const {
        std::vector<int> v;
        for (int l = 0; l < 512; ++l) if (at.count("blk." + std::to_string(l) + ".ffn_up_exps.weight") && at.count("blk." + std::to_string(l) + ".ffn_down_exps.weight")) v.push_back(l);
        return v;
    }
};
/// `per` experts from each of `nl` layers spread over the file
inline bool read_experts(const char* path, int nl, int per, std::vector<std::vector<uint8_t>>& out, std::string& err) {
    Gguf g;
    if (!g.open(path, err)) return false;
    const std::vector<int> l = g.layers();
    if (l.empty()) { err = "no expert tensors"; return false; }
    for (int i = 0; i < nl; ++i)
        for (int k = 0; k < per; ++k) {
            out.emplace_back(kUp + kDown);
            if (!g.expert(l[(size_t) i * l.size() / (size_t) nl], (37 * i + 211 * k + 5) % 512, out.back().data())) { err = "an expert could not be read"; return false; }
        }
    return true;
}
}  // namespace nano_rows
