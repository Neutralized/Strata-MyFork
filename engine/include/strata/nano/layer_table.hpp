// include/strata/nano/layer_table.hpp - NemoChonk-Nano's 40 blocks: which mixer and which FFN each one has, and the
// ordinals that index the per-kind pools (GDP states, DSA caches, MoE expert tables, dense FFN weights).
//
// The pattern is fixed for the Nano build and known at compile time (`kNanoPattern`, constexpr helpers for kernels and
// machinery loops); `read_layer_table` derives it from a GGUF's per-layer arrays exactly as UP parse_nc_config_from_gguf
// does (attention.head_count_kv > 0 -> DSA else GDP; expert_feed_forward_length > 0 -> MoE, else feed_forward_length
// > 0 -> Dense, else no FFN) and refuses a file whose pattern differs from the compiled one.
//
//   DSA   at 3, 7, 12, 17, 22, 27, 32, 36   (8)      GDP everywhere else (32)
//   Dense at 0, 1, 38, 39                    (4)      None at 2, 6, 11, 16, 21, 26, 31, 35 (8)      MoE elsewhere (28)
//
// Header-only and GPU-free.
#pragma once

#include "strata/artifact/gguf_reader.hpp"
#include "strata/nano/shape.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <string>

namespace strata::nano {

enum class Mixer : uint8_t { GDP = 0, DSA = 1 };
enum class Ffn : uint8_t { None = 0, Dense = 1, MoE = 2 };

inline constexpr int kGdpLayers = 32, kDsaLayers = 8, kMoeLayers = 28, kDenseLayers = 4, kNoFfnLayers = 8;

/// One character pair per block, UP's hybrid_layer_pattern alphabet: mixer 'M' (GDP) / '*' (DSA), then the FFN
/// 'E' (MoE) / '-' (dense) / '.' (none; UP writes nothing).
inline constexpr const char kNanoPattern[2 * kLayers + 1] =
    "M-M-M.*EMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEMEM.*EMEMEM.*EMEM-M-";

constexpr Mixer mixer_of(int layer) { return kNanoPattern[2 * layer] == '*' ? Mixer::DSA : Mixer::GDP; }
constexpr Ffn ffn_of(int layer) {
    return kNanoPattern[2 * layer + 1] == 'E' ? Ffn::MoE : kNanoPattern[2 * layer + 1] == '-' ? Ffn::Dense : Ffn::None;
}
constexpr bool is_dsa(int layer) { return mixer_of(layer) == Mixer::DSA; }
constexpr bool has_moe(int layer) { return ffn_of(layer) == Ffn::MoE; }

/// One block.  Ordinals are -1 where the block has no such part.
struct NanoLayer {
    int16_t layer = 0;       ///< 0..39
    Mixer mixer = Mixer::GDP;
    Ffn ffn = Ffn::None;
    int16_t mixer_ord = -1;  ///< GDP: 0..31, the GDP state pool slot; DSA: 0..7, the DSA KV + indexer-K cache slot
    int16_t moe_ord = -1;    ///< MoE: 0..27, the expert table / expert cache row (UP moe_idx); -1 otherwise
    int16_t dense_ord = -1;  ///< Dense: 0..3 (layers 0, 1, 38, 39); -1 otherwise
};

/// The whole trunk, in layer order, plus the per-kind counts.
struct NanoLayerTable {
    std::array<NanoLayer, kLayers> rows{};
    int n_gdp = 0, n_dsa = 0, n_moe = 0, n_dense = 0, n_none = 0;
    const NanoLayer& operator[](int l) const { return rows[(size_t) l]; }
};

/// The compiled table (no file needed): what read_layer_table must reproduce.
constexpr NanoLayerTable compiled_layer_table() {
    NanoLayerTable t{};
    for (int l = 0; l < kLayers; ++l) {
        NanoLayer r{};
        r.layer = (int16_t) l;
        r.mixer = mixer_of(l);
        r.ffn = ffn_of(l);
        r.mixer_ord = (int16_t) (r.mixer == Mixer::DSA ? t.n_dsa++ : t.n_gdp++);
        if (r.ffn == Ffn::MoE) r.moe_ord = (int16_t) t.n_moe++;
        else if (r.ffn == Ffn::Dense) r.dense_ord = (int16_t) t.n_dense++;
        else ++t.n_none;
        t.rows[(size_t) l] = r;
    }
    return t;
}
inline constexpr NanoLayerTable kLayerTable = compiled_layer_table();
static_assert(kLayerTable.n_gdp == kGdpLayers && kLayerTable.n_dsa == kDsaLayers && kLayerTable.n_moe == kMoeLayers &&
              kLayerTable.n_dense == kDenseLayers && kLayerTable.n_none == kNoFfnLayers, "nano: kNanoPattern counts");

namespace detail {
inline bool layer_array(const strata::GgufFile& g, const char* key, int n, const strata::MetaValue*& out, std::string& err) {
    out = g.get(std::string("nemochonk.") + key);
    if (out == nullptr || out->type != strata::MetaType::ARRAY || out->count < (uint64_t) n || out->items.size() < (size_t) n) {
        err = std::string("nemochonk.") + key + " must be a per-layer array of at least " + std::to_string(n) + " entries";
        return false;
    }
    return true;
}
inline int64_t at(const strata::MetaValue* a, int l) { return (int64_t) a->items[(size_t) l].u; }
}  // namespace detail

/// Builds the trunk table from the metadata shard `g` (the per-layer arrays; no tensor is read) and checks it against
/// the compiled pattern.  False with `err` naming the first block that differs.
inline bool read_layer_table(const strata::GgufFile& g, NanoLayerTable& t, std::string& err) {
    const strata::MetaValue *kv = nullptr, *ef = nullptr, *ff = nullptr;
    if (!detail::layer_array(g, "attention.head_count_kv", kLayers, kv, err) ||
        !detail::layer_array(g, "expert_feed_forward_length", kLayers, ef, err) ||
        !detail::layer_array(g, "feed_forward_length", kLayers, ff, err))
        return false;
    t = NanoLayerTable{};
    for (int l = 0; l < kLayers; ++l) {
        NanoLayer r{};
        r.layer = (int16_t) l;
        const int64_t kvh = detail::at(kv, l), efl = detail::at(ef, l), ffl = detail::at(ff, l);
        r.mixer = kvh > 0 ? Mixer::DSA : Mixer::GDP;
        if (r.mixer == Mixer::DSA && kvh != kDsaKvHeads) {
            err = "nemochonk.attention.head_count_kv[" + std::to_string(l) + "] is " + std::to_string(kvh) + ", Nano's DSA has 1 KV head";
            return false;
        }
        r.mixer_ord = (int16_t) (r.mixer == Mixer::DSA ? t.n_dsa++ : t.n_gdp++);
        if (efl > 0) {
            if (efl != kExpertFF) { err = "nemochonk.expert_feed_forward_length[" + std::to_string(l) + "] is not 4096"; return false; }
            r.ffn = Ffn::MoE;
            r.moe_ord = (int16_t) t.n_moe++;
        } else if (ffl > 0) {
            if (ffl != kDenseFF) { err = "nemochonk.feed_forward_length[" + std::to_string(l) + "] is not 12288"; return false; }
            r.ffn = Ffn::Dense;
            r.dense_ord = (int16_t) t.n_dense++;
        } else {
            r.ffn = Ffn::None;
            ++t.n_none;
        }
        const NanoLayer& c = kLayerTable[l];
        if (r.mixer != c.mixer || r.ffn != c.ffn) {
            err = "block " + std::to_string(l) + " is not the compiled Nano pattern (" + std::string(1, kNanoPattern[2 * l]) +
                  std::string(1, kNanoPattern[2 * l + 1]) + ")";
            return false;
        }
        t.rows[(size_t) l] = r;
    }
    return true;
}

inline const char* mixer_name(Mixer m) { return m == Mixer::DSA ? "DSA" : "GDP"; }
inline const char* ffn_name(Ffn f) { return f == Ffn::MoE ? "MoE" : f == Ffn::Dense ? "Dense" : "None"; }

/// The table as text: one line per block, then the counts and the per-kind layer lists.
inline std::string format_layer_table(const NanoLayerTable& t) {
    std::string out;
    char line[160];
    for (int l = 0; l < kLayers; ++l) {
        const NanoLayer& r = t[l];
        std::snprintf(line, sizeof line, "  blk %2d  %-3s #%-2d  %-5s", l, mixer_name(r.mixer), r.mixer_ord, ffn_name(r.ffn));
        out += line;
        if (r.moe_ord >= 0) { std::snprintf(line, sizeof line, " moe #%d", r.moe_ord); out += line; }
        if (r.dense_ord >= 0) { std::snprintf(line, sizeof line, " dense #%d", r.dense_ord); out += line; }
        out += "\n";
    }
    auto list = [&](const char* name, int n, auto pred) {
        std::snprintf(line, sizeof line, "  %-5s %2d:", name, n);
        out += line;
        for (int l = 0; l < kLayers; ++l)
            if (pred(t[l])) { std::snprintf(line, sizeof line, " %d", l); out += line; }
        out += "\n";
    };
    list("GDP", t.n_gdp, [](const NanoLayer& r) { return r.mixer == Mixer::GDP; });
    list("DSA", t.n_dsa, [](const NanoLayer& r) { return r.mixer == Mixer::DSA; });
    list("MoE", t.n_moe, [](const NanoLayer& r) { return r.ffn == Ffn::MoE; });
    list("Dense", t.n_dense, [](const NanoLayer& r) { return r.ffn == Ffn::Dense; });
    list("None", t.n_none, [](const NanoLayer& r) { return r.ffn == Ffn::None; });
    return out;
}

}  // namespace strata::nano
